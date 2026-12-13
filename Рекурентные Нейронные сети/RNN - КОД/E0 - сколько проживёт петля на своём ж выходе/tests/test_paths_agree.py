"""
Главная проверка корректности модели, которую можно провести без GPU.

Проход по всей длине (используется при обучении и при замере CE) и
пошаговый проход с состоянием (используется при порождении) - это два
разных куска кода, считающих одно и то же. Если они разойдутся, эксперимент
будет обучаться на одном, а мерить другое, и никто этого не заметит.

Тест: на случайной маленькой модели прогнать одну и ту же
последовательность обоими путями и сравнить логиты.
"""
import sys
import os
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from e0.config import Config          # noqa: E402
from e0 import model as M             # noqa: E402


def main():
    torch.manual_seed(0)
    cfg = Config(dry_run=True, device="cpu", kernel="torch",
                 dry_n_layer=3, dry_n_embd=128, dry_vocab=512,
                 lora_rank=4, lora_alpha=8.0)
    m, info = M.prepare(cfg, None, verbose=True)
    m.eval()

    # чтобы LoRA не была тождественной, наполняем её случайным
    with torch.no_grad():
        for name, p in m.named_parameters():
            if "lora_B" in name:
                p.normal_(std=0.02)

    B, T = 3, 48
    idx = torch.randint(0, cfg.dry_vocab, (B, T))

    with torch.no_grad():
        gpt = m(idx)                                   # [B, T, V]

        state = m.init_state(B, "cpu", torch.float32)
        outs = []
        for t in range(T):
            logits, state = m.step(idx[:, t], state)
            outs.append(logits)
        rnn = torch.stack(outs, dim=1)

    d = (gpt - rnn).abs()
    rel = d.max().item() / max(gpt.abs().max().item(), 1e-9)
    print(f"max |разница| = {d.max().item():.3e}   относительно = {rel:.3e}")
    assert rel < 1e-4, "пути разошлись, это ошибка в модели"

    # проверка, что сравнение вообще о чём-то: выходы не вырождены
    spread = (gpt.std(dim=-1).mean().item())
    assert spread > 1e-6, "логиты постоянны, сравнение ничего не проверяет"

    # проверка, что состояние действительно несёт прошлое:
    # меняем первый токен - логиты в конце обязаны измениться
    idx2 = idx.clone()
    idx2[:, 0] = (idx2[:, 0] + 1) % cfg.dry_vocab
    with torch.no_grad():
        gpt2 = m(idx2)
    far = (gpt[:, -1] - gpt2[:, -1]).abs().max().item()
    print(f"разброс логитов = {spread:.3e}, влияние первого токена на "
          f"последнюю позицию = {far:.3e}")
    assert far > 100 * d.max().item(), (
        "влияние прошлого сравнимо с погрешностью сравнения: тест бессилен")

    # заодно: обратный проход по LoRA не должен давать NaN
    m.train()
    loss = torch.nn.functional.cross_entropy(
        m(idx)[:, :-1].reshape(-1, cfg.dry_vocab), idx[:, 1:].reshape(-1))
    loss.backward()
    g = [p.grad for n, p in m.named_parameters() if p.grad is not None]
    assert g, "градиенты не пришли ни в один параметр LoRA"
    assert all(torch.isfinite(x).all() for x in g), "NaN/inf в градиентах"
    print(f"loss={loss.item():.4f}, градиенты пришли в {len(g)} тензоров, конечны")
    print("OK")


if __name__ == "__main__":
    main()
