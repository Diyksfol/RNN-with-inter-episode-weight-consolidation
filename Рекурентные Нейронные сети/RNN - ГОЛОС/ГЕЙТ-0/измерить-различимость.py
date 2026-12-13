# -*- coding: utf-8 -*-
"""Замер различимости текста: гейт 0 проекта.

Запускать рядом с пакетом `e0` (нужны e0/metrics.py, e0/model.py,
e0/tokenizer.py и базовый чекпойнт). Видеокарта не нужна: один проход без
градиента.

ЗАЧЕМ ТРИ ОТНОШЕНИЯ, А НЕ ОДНО
------------------------------
Документ `РАЗЛИЧИМОСТЬ-ТЕКСТОВ-МИРА.md` определяет меру как «отношение средней
ошибки по верхней ДЕСЯТОЙ части окон к средней по ВСЕМ окнам». Опорные числа
2.03 и 2.14, к которым приложены пороги 1.3 и 1.7, получены в E0 иначе: это
отношение среднего уровня потока `pick` (случайная половина ВЕРХНИХ ДВАДЦАТИ
процентов по ошибке, `archive_pick_hi_share = 0.2`) к среднему уровню потока
`nopick` (окна ВНЕ верхнего слоя, то есть нижние 80%). Проверено чтением
`e0/runner.py` (строки 509-530) и `e0/config.py` (169-187).

Числитель и знаменатель разные, поэтому шкалы не совпадают, и прикладывать
порог, объявленный на одной, к числу, посчитанному по другой, нельзя. Пока
расхождение не разобрано владельцем документа, скрипт печатает все три
отношения сразу: это стоит один и тот же проход.

R_doc  = mean(верхние 10%) / mean(все окна)          формула документа
R_alt  = mean(верхние 10%) / mean(остальные 90%)     та же десятая, другой знаменатель
R_e0   = mean(верхние 20%) / mean(нижние 80%)        как получены опоры 2.03 и 2.14

ЧТО МЕРИТЬ, ЧТОБЫ ЧИСЛО БЫЛО СРАВНИМО
-------------------------------------
Опоры сняты на СОБСТВЕННОМ ПОРОЖДЕНИИ модели (`syn` в runner.py), а не на
внешнем тексте. Поэтому просьба ветки ГОЛОС: прогнать одной и той же
процедурой, одной моделью, в один заход:
  1) три корпуса ветки ГОЛОС (файлы rows-A/B/C.npy или corpus-*.txt),
  2) корпус A из E0 (Википедия) тем же объёмом окон,
  3) собственное порождение базовой модели, 256 окон.
Тогда шкала своя и внутренне сравнимая, а опоры перепроверяются заодно.

НАРЕЗКА
-------
Назначена веткой ГОЛОС: `to_rows` из `e0/corpus_screen.py`, gen_len=512,
n_rows=256, seed=1. Не «резать подряд»: to_rows уже применялась к корпусам
кандидатам, поэтому нарезка совпадает с тем, чем меряли их.

Запуск:
    python3 измерить-различимость.py rows-A.npy rows-B.npy rows-C.npy \
        --checkpoint путь/к/rwkv7-g1d-0.1b.pth
    python3 измерить-различимость.py --dry        # проверка арифметики
"""
from __future__ import annotations

import argparse
import pathlib

import numpy as np

GEN_LEN, N_ROWS, SEED = 512, 256, 1


# ------------------------------------------------------------------ мера

def ratios(err: np.ndarray) -> dict:
    """Три отношения по массиву ошибок на окно (бит на токен)."""
    n = err.shape[0]
    order = np.argsort(-err)                      # по убыванию ошибки
    k10 = max(1, int(round(n * 0.10)))
    k20 = max(1, int(round(n * 0.20)))
    top10, rest90 = err[order[:k10]], err[order[k10:]]
    top20, rest80 = err[order[:k20]], err[order[k20:]]
    return {
        "R_doc": float(top10.mean() / err.mean()),
        "R_alt": float(top10.mean() / rest90.mean()),
        "R_e0": float(top20.mean() / rest80.mean()),
        "mean": float(err.mean()),
        "top10": float(top10.mean()),
        "top20": float(top20.mean()),
        "rest80": float(rest80.mean()),
        "n": int(n),
    }


def bootstrap(err: np.ndarray, draws: int = 200, size: int = 256,
              seed: int = 7) -> dict:
    """Разброс каждого отношения по подвыборкам окон.

    Просьба ветки ГОЛОС: число со средним и разбросом, а не одно значение.
    В E0 одиночные окна в родственной пробе давали разброс от -0.575 до
    -1.257 при истинном уровне около -0.16.
    """
    rng = np.random.default_rng(seed)
    size = min(size, err.shape[0])
    acc = {"R_doc": [], "R_alt": [], "R_e0": []}
    for _ in range(draws):
        sub = err[rng.choice(err.shape[0], size=size, replace=True)]
        r = ratios(sub)
        for k in acc:
            acc[k].append(r[k])
    return {k: (float(np.mean(v)), float(np.std(v))) for k, v in acc.items()}


def report(имя: str, err: np.ndarray) -> None:
    r = ratios(err)
    b = bootstrap(err)
    print("\n%s  (окон %d)" % (имя, r["n"]))
    print("  средняя ошибка по всем окнам, бит/токен: %.4f" % r["mean"])
    print("  верхние 10%%: %.4f   верхние 20%%: %.4f   нижние 80%%: %.4f"
          % (r["top10"], r["top20"], r["rest80"]))
    for ключ, пояснение in (("R_doc", "формула документа, верх10/все"),
                            ("R_alt", "верх10/остальные90"),
                            ("R_e0", "как получены опоры, верх20/нижние80")):
        m, s = b[ключ]
        print("  %-6s %.3f   (бутстрап %.3f ± %.3f)  %s"
              % (ключ, r[ключ], m, s, пояснение))


# ------------------------------------------------------- источники окон

def rows_from_npy(path: str) -> np.ndarray:
    return np.load(path)


def rows_from_txt(path: str, vocab: str) -> np.ndarray:
    from e0 import tokenizer as TOK
    tok = TOK.RWKV_TOKENIZER(vocab)
    ids = np.array(tok.encode(pathlib.Path(path).read_text(encoding="utf-8")),
                   dtype=np.int64)
    total = ids.shape[0]
    if total < N_ROWS * GEN_LEN:
        raise SystemExit("в %s меньше %d токенов" % (path, N_ROWS * GEN_LEN))
    starts = np.arange(0, total - GEN_LEN, GEN_LEN)
    np.random.default_rng(SEED).shuffle(starts)
    return np.stack([ids[s:s + GEN_LEN]
                     for s in starts[:N_ROWS]]).astype(np.uint16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--checkpoint")
    ap.add_argument("--vocab", default="rwkv_vocab_v20230424.txt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--dry", action="store_true",
                    help="проверка арифметики без модели")
    a = ap.parse_args()

    if a.dry:
        rng = np.random.default_rng(0)
        # ровный источник: все окна предсказываются одинаково
        report("холостой: ровный источник", rng.normal(3.0, 0.01, 256))
        # различимый источник: тяжёлый хвост, как у настоящего текста
        report("холостой: различимый источник",
               rng.lognormal(1.0, 0.6, 256))
        return

    if not a.paths or not a.checkpoint:
        raise SystemExit("нужны пути к окнам и --checkpoint")

    # Вызовы сверены с исходниками 1.24: e0/model.py:655 prepare(cfg, ckpt),
    # e0/config.py:104 Config (device, kernel, ce_batch).
    from e0 import metrics as MET, model as MOD, config as CFG
    cfg = CFG.Config(device=a.device, kernel="torch", ce_batch=a.batch)
    model, info = MOD.prepare(cfg, a.checkpoint)
    print("[model]", info)
    for p in a.paths:
        rows = (rows_from_npy(p) if p.endswith(".npy")
                else rows_from_txt(p, a.vocab))
        err = MET.cross_entropy_bits_per_row(model, rows, a.device,
                                             batch=a.batch)
        np.save(pathlib.Path(p).stem + "-err.npy", err)
        report(p, err)


if __name__ == "__main__":
    main()
