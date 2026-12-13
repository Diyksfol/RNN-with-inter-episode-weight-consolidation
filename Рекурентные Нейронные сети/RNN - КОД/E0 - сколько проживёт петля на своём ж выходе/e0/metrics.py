"""
Метрики раздела 7 ТЗ.

Главная - ошибка предсказания на замерочном корпусе B, в битах на токен.
Считается по подвыборке блоков B. Подвыборка - детерминированная функция
номера цикла и общей затравки, то есть на одном цикле она ОДНА И ТА ЖЕ
для всех режимов (требование заказчика от 09-08-2026). Разброс этой
величины по циклам в режиме frozen и есть шум измерения; при фиксированной
модели и фиксированном тексте он был бы нулевым, поэтому подвыборка и нужна.

Вспомогательные считаются по порождённому тексту и в подвыборке не нуждаются:
там шум даёт само сэмплирование.
"""
from typing import Dict

import numpy as np
import torch


# ------------------------------------------------------------- главная метрика

def ce_block_indices(n_blocks: int, fraction: float, seed: int, cycle: int) -> np.ndarray:
    rng = np.random.default_rng((seed * 1_000_003 + cycle) % (2 ** 63))
    k = max(1, int(round(n_blocks * fraction)))
    return np.sort(rng.choice(n_blocks, size=k, replace=False))


@torch.no_grad()
def cross_entropy_bits(model, blocks: np.ndarray, device: str,
                       batch: int = 2, logit_chunk: int = 2048) -> float:
    """blocks: [n, L] uint16. Возвращает средние биты на токен."""
    model.eval()
    total_bits, total_tokens = 0.0, 0
    ln2 = float(np.log(2.0))
    for s in range(0, blocks.shape[0], batch):
        chunk = torch.from_numpy(blocks[s:s + batch].astype(np.int64)).to(device)
        hidden = model(chunk, return_hidden=True)          # [b, L, C]
        b, L, C = hidden.shape
        h = hidden[:, :-1].reshape(-1, C)
        tgt = chunk[:, 1:].reshape(-1)
        for i in range(0, h.shape[0], logit_chunk):
            logits = model.head(h[i:i + logit_chunk])
            loss = torch.nn.functional.cross_entropy(
                logits.float(), tgt[i:i + logit_chunk], reduction="sum")
            total_bits += loss.item() / ln2
            total_tokens += logits.shape[0]
    return total_bits / max(total_tokens, 1)


def cross_entropy_bits_per_row(model, blocks: np.ndarray, device: str,
                               batch: int = 2, logit_chunk: int = 2048) -> np.ndarray:
    """То же, что cross_entropy_bits, но по каждой строке отдельно.

    Нужно отборщику по убывающей ошибке предсказания (режим archive_pick при
    archive_pick_by="error"): чтобы пометить окна, которые модель предсказывает
    хуже всего, надо знать ошибку КАЖДОГО окна, а не среднюю по пачке.

    Возвращает массив [n] бит на токен. Обучение не трогает: это forward без
    градиента, ровно как обычный замер.
    """
    model.eval()
    ln2 = float(np.log(2.0))
    out = np.zeros(blocks.shape[0], dtype=np.float64)
    with torch.no_grad():
        for s in range(0, blocks.shape[0], batch):
            chunk = torch.from_numpy(blocks[s:s + batch].astype(np.int64)).to(device)
            hidden = model(chunk, return_hidden=True)       # [b, L, C]
            b, L, C = hidden.shape
            h = hidden[:, :-1].reshape(-1, C)
            tgt = chunk[:, 1:].reshape(-1)
            per_tok = torch.empty(h.shape[0], dtype=torch.float32, device=device)
            for i in range(0, h.shape[0], logit_chunk):
                logits = model.head(h[i:i + logit_chunk])
                per_tok[i:i + logit_chunk] = torch.nn.functional.cross_entropy(
                    logits.float(), tgt[i:i + logit_chunk], reduction="none")
            per_row = per_tok.view(b, L - 1).mean(dim=1) / ln2
            out[s:s + b] = per_row.detach().cpu().numpy()
    return out


# ------------------------------------------------------- метрики разнообразия

def _ngram_view(rows: np.ndarray, n: int) -> np.ndarray:
    """Все n-граммы внутри строк (через границы строк не считаем)."""
    L = rows.shape[1]
    if L < n:
        return np.zeros((0, n), dtype=rows.dtype)
    w = np.lib.stride_tricks.sliding_window_view(rows, n, axis=1)
    return np.ascontiguousarray(w.reshape(-1, n))


def _unique_fraction(rows: np.ndarray, n: int) -> float:
    g = _ngram_view(rows.astype(np.uint16), n)
    if g.shape[0] == 0:
        return float("nan")
    v = g.view([("", g.dtype)] * n).ravel()
    return float(len(np.unique(v)) / g.shape[0])


def _repeated_share(rows: np.ndarray, n: int = 8) -> float:
    """Доля позиций, попавших хотя бы в одну n-грамму, встречающуюся
    внутри своей строки больше одного раза."""
    rows = rows.astype(np.uint16)
    n_seq, L = rows.shape
    if L < n:
        return float("nan")
    covered = 0
    for i in range(n_seq):
        g = np.lib.stride_tricks.sliding_window_view(rows[i], n)
        v = np.ascontiguousarray(g).view([("", rows.dtype)] * n).ravel()
        _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        rep = cnt[inv] > 1
        mask = np.zeros(L, dtype=bool)
        idx = np.nonzero(rep)[0]
        for off in range(n):
            mask[idx + off] = True
        covered += int(mask.sum())
    return covered / (n_seq * L)


def _loop_onset(rows: np.ndarray, max_period: int = 32) -> float:
    """Средняя позиция, на которой порождение зациклилось.

    Зацикливание в позиции t с периодом p: последние p токенов в точности
    повторяют предыдущие p. Ищем наименьшее t по всем p <= max_period.
    Если не зациклилось, засчитываем полную длину.
    """
    rows = rows.astype(np.int64)
    n_seq, L = rows.shape
    best = np.full(n_seq, L, dtype=np.int64)
    for p in range(1, min(max_period, L // 2) + 1):
        eq = rows[:, p:] == rows[:, :-p]          # eq[:, j] <=> row[j+p]==row[j]
        # нужен прогон из p подряд идущих True, заканчивающийся в позиции j
        run = np.zeros_like(eq, dtype=np.int32)
        run[:, 0] = eq[:, 0]
        for j in range(1, eq.shape[1]):
            run[:, j] = np.where(eq[:, j], run[:, j - 1] + 1, 0)
        hit = run >= p
        for i in range(n_seq):
            w = np.nonzero(hit[i])[0]
            if w.size:
                t = int(w[0]) + p            # позиция в исходной строке
                if t < best[i]:
                    best[i] = t
    return float(best.mean())


def eot_share(rows: np.ndarray) -> float:
    """Доля токенов "конец документа" (номер 0).

    Отдельная метрика, потому что это самостоятельный способ схлопнуться:
    модель может начать сыпать разделителями вместо текста, и разнообразие
    n-грамм при этом даже не просядет.
    """
    return float((rows.astype(np.int64) == 0).mean())


def diversity(rows: np.ndarray) -> Dict[str, float]:
    return {
        "uniq_3gram": round(_unique_fraction(rows, 3), 5),
        "uniq_5gram": round(_unique_fraction(rows, 5), 5),
        "active_vocab": int(len(np.unique(rows))),
        "repeated_share_8": round(_repeated_share(rows, 8), 5),
        "loop_onset": round(_loop_onset(rows), 2),
        "eot_share": round(eot_share(rows), 5),
    }
