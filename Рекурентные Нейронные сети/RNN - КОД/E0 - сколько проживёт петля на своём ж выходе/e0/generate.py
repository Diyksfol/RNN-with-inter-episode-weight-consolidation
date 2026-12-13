"""
Пакетное порождение с резидентным состоянием.

Требование ТЗ 5.4: порождение обязано быть пакетным. Здесь пакет ведётся
в общем такте: на каждом шаге все последовательности пакета делают один
шаг. Затравки разной длины это не мешает - последовательность, у которой
затравка ещё не кончилась, подаёт очередной токен затравки, а остальные
подают то, что сами насэмплировали. Отдельного механизма выравнивания
не требуется.

Порождение идёт в fp32 без autocast. Причина: скорость здесь не узкое
место (порождение стоит секунды против минут обучения), а смешение типов
в пошаговом проходе - лишний источник расхождений с проходом по всей длине.
"""
from typing import List

import numpy as np
import torch


@torch.no_grad()
def _sample(logits: torch.Tensor, temperature: float, top_p: float,
            gen: torch.Generator) -> torch.Tensor:
    """logits: [B, V] -> [B] токенов."""
    if temperature != 1.0:
        logits = logits / max(temperature, 1e-6)
    probs = torch.softmax(logits.float(), dim=-1)
    if top_p < 1.0:
        sp, si = torch.sort(probs, dim=-1, descending=True)
        cum = torch.cumsum(sp, dim=-1)
        # оставляем минимальный префикс, чья сумма достигает top_p
        keep = (cum - sp) < top_p
        keep[:, 0] = True
        sp = sp * keep
        sp = sp / sp.sum(dim=-1, keepdim=True)
        idx = torch.multinomial(sp, num_samples=1, generator=gen)
        return si.gather(-1, idx).squeeze(-1)
    return torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)


@torch.no_grad()
def generate_rows(model, prompts: List[List[int]], gen_len: int,
                  temperature: float, top_p: float, gen: torch.Generator,
                  device: str) -> np.ndarray:
    """prompts: список списков токенов, по одному на последовательность пакета.

    Возвращает [len(prompts), gen_len] uint16 - только порождённые токены,
    без затравки.
    """
    was_training = model.training
    model.eval()
    B = len(prompts)
    lens = torch.tensor([len(p) for p in prompts], device=device)
    max_len = int(lens.max().item())
    pad = torch.zeros(B, max_len, dtype=torch.long, device=device)
    for i, p in enumerate(prompts):
        pad[i, :len(p)] = torch.tensor(p, dtype=torch.long, device=device)

    state = model.init_state(B, device, torch.float32)
    cur = pad[:, 0].clone()
    steps = max_len + gen_len
    # позиция t+1 кладётся в столбец t; выгрузка на CPU один раз в конце,
    # иначе на каждом шаге получаем синхронизацию с видеокартой
    tape = torch.zeros(B, steps, dtype=torch.long, device=device)

    for t in range(steps):
        logits, state = model.step(cur, state)
        nxt = _sample(logits, temperature, top_p, gen)
        t1 = t + 1
        if t1 < max_len:
            cur = torch.where(lens > t1, pad[:, t1], nxt)
        else:
            cur = nxt
        tape[:, t] = cur

    tape_cpu = tape.to("cpu").numpy()
    rows = np.zeros((B, gen_len), dtype=np.uint16)
    for i in range(B):
        start = len(prompts[i]) - 1     # столбец, где лежит позиция L_i
        rows[i] = tape_cpu[i, start:start + gen_len].astype(np.uint16)
    if was_training:
        model.train()
    return rows


def generate_corpus(model, tok, seed_list: List[str], n_rows: int, cfg,
                    gen: torch.Generator, device: str,
                    progress=None) -> np.ndarray:
    """Порождает n_rows строк по cfg.gen_len токенов. Затравки берутся из
    seed_list по кругу, порядок один и тот же во всех режимах."""
    enc = [tok.encode(s) for s in seed_list]
    out = []
    done = 0
    while done < n_rows:
        b = min(cfg.gen_batch, n_rows - done)
        prompts = [enc[(done + i) % len(enc)] for i in range(b)]
        out.append(generate_rows(model, prompts, cfg.gen_len,
                                 cfg.gen_temperature, cfg.gen_top_p, gen, device))
        done += b
        if progress:
            progress(done, n_rows)
    return np.concatenate(out, axis=0)
