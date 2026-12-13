"""Отбор корпусов поставки: замер теми же метриками, что и E0.

Зачем отдельный файл. Чат Дизайна написал corpus_screen.py со своими
реализациями разнообразия, и его числа с числами E0 несравнимы: определения
разошлись в трёх местах сразу (см. ниже). Здесь метрики не переписаны, а
взяты из e0/metrics.py как есть, и токенизатор тот же самый. Значит uniq5
кандидата можно класть на одну шкалу с uniq5 узкого корпуса (0.209), полки
anchor10 (0.044) и порождения frozen (0.951).

ТРИ РАСХОЖДЕНИЯ, из-за которых считать надо здесь, а не там:

1. Токенизатор. E0 меряет в токенах RWKV world (словарь 65536). Словесный
   токенизатор даёт другой словарь и другие n-граммы: на шаблонном тексте
   он показал словарь 28 против 437 у того же по узости корпуса в токенах
   RWKV. Это разница инструмента, а не текста.

2. Границы окон. В E0 n-граммы считаются ВНУТРИ строк по 512 токенов и через
   границы не переходят. Если склеить выборку в один поток, на каждом стыке
   появляются n-граммы, которых в смеси не будет.

3. Определение повторов и петли. В E0 доля повторов это доля ПОЗИЦИЙ,
   накрытых 8-граммой, встречающейся в своей строке больше одного раза
   (обе встречи, а не только вторая). Петля это позиция, начиная с которой
   последние p токенов в точности повторяют предыдущие p при p <= 32, то
   есть настоящая периодичность, а не первый повтор 8-граммы. Первый повтор
   срабатывает много раньше и меряет другое.

Запуск:
    python3 -m e0.corpus_screen путь [путь ...] --vocab rwkv_vocab_v20230424.txt
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from . import metrics as MET
from . import tokenizer as TOK

VOCAB_URL = ("https://raw.githubusercontent.com/BlinkDL/ChatRWKV/main/"
             "tokenizer/rwkv_vocab_v20230424.txt")


def read_candidate(path: str):
    p = pathlib.Path(path)
    if p.is_file():
        return p.read_text(encoding="utf-8", errors="replace"), 1
    parts, n = [], 0
    for f in sorted(p.rglob("*")):
        if f.is_file() and f.suffix.lower() in (".txt", ".md", ""):
            parts.append(f.read_text(encoding="utf-8", errors="replace"))
            n += 1
    return "\n\n".join(parts), n


def to_rows(ids: np.ndarray, n_rows: int, gen_len: int, seed: int = 1):
    """Ровно n_rows строк по gen_len токенов, кусками вразбивку.

    Вразбивку, а не подряд с начала: у книги начало это оглавление и
    предисловие, и разнообразие вышло бы не тем, что попадёт в смесь.
    Ровно столько же строк, сколько меряет E0, потому что доля уникальных
    n-грамм падает с размером выборки и между выборками разного размера
    несравнима.
    """
    total = ids.shape[0]
    if total < n_rows * gen_len:
        return None
    starts = np.arange(0, total - gen_len, gen_len)
    np.random.default_rng(seed).shuffle(starts)
    pick = starts[:n_rows]
    return np.stack([ids[s:s + gen_len] for s in pick]).astype(np.uint16)


def supply(total_tokens: int, nights: int = 300, self_per_night: int = 5000,
           shares=(0.10, 0.25, 0.50)):
    out = {}
    for s in shares:
        need = int(self_per_night * s / (1 - s) * nights)
        out[f"{int(s * 100)}%"] = dict(
            need=need, enough=total_tokens >= need,
            laps=round(need / total_tokens, 2) if total_tokens else None)
    return out


def screen(paths, vocab_path: str, n_rows: int = 256, gen_len: int = 512,
           nights: int = 300, self_per_night: int = 5000, dump_dir=None):
    tok = TOK.get_tokenizer(vocab_path, VOCAB_URL)
    rows_out = []
    for path in paths:
        text, nfiles = read_candidate(path)
        if not text.strip():
            print(f"пусто: {path}")
            continue
        ids = np.array(tok.encode(text), dtype=np.int64)
        r = dict(кандидат=pathlib.Path(path).name, файлов=nfiles,
                 знаков=len(text), токенов=int(ids.shape[0]))
        rows = to_rows(ids, n_rows, gen_len)
        if rows is None:
            r["мал"] = True
            r.update({k: None for k in ("uniq_3gram", "uniq_5gram",
                                        "active_vocab", "repeated_share_8",
                                        "loop_onset", "eot_share")})
        else:
            r["мал"] = False
            r.update(MET.diversity(rows))
        r["поставка"] = supply(int(ids.shape[0]), nights, self_per_night)
        rows_out.append(r)
        if dump_dir and rows is not None:
            d = pathlib.Path(dump_dir)
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / f"{pathlib.Path(path).name}.rows.npy", rows)
    return rows_out


def report(rows, n_rows, gen_len):
    print(f"\nВыборка на кандидата: {n_rows} строк по {gen_len} токенов "
          f"= {n_rows * gen_len} токенов, токенизатор RWKV world.")
    print("Опорные числа E0 в той же метрике: узкий корпус механизма речи "
          "uniq5 0.209 словарь 437;")
    print("порождение необучавшейся модели 0.951 и 5125; полка anchor10 "
          "0.044 и 1134.\n")
    head = (f"{'кандидат':<24}{'uniq5':>8}{'uniq3':>8}{'повтор8':>9}"
            f"{'петля':>8}{'словарь':>9}{'токенов':>12}")
    print(head)
    print("-" * len(head))
    small = []
    for r in rows:
        if r["мал"]:
            small.append(r["кандидат"])
            print(f"{r['кандидат'][:22] + ' !':<24}{'мал для выборки':>41}"
                  f"{r['токенов']:>12,}")
            continue
        print(f"{r['кандидат'][:22]:<24}{r['uniq_5gram']:>8.3f}"
              f"{r['uniq_3gram']:>8.3f}{r['repeated_share_8']:>9.3f}"
              f"{r['loop_onset']:>8.0f}{r['active_vocab']:>9}"
              f"{r['токенов']:>12,}")
    if small:
        print("\n! меньше выборки, мерить нечем и числа несравнимы: "
              + ", ".join(small))
    print("\nХватит ли на 300 суток без повторов:")
    for r in rows:
        s_ = r["поставка"]
        cells = "  ".join(
            f"{k}: " + ("да" if v["enough"] else f"нет, x{v['laps']}")
            for k, v in s_.items())
        print(f"  {r['кандидат'][:22]:<24}{cells}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--vocab", default="rwkv_vocab_v20230424.txt",
                    help="путь к словарю токенизатора RWKV world")
    ap.add_argument("--rows", type=int, default=256)
    ap.add_argument("--gen-len", type=int, default=512)
    ap.add_argument("--nights", type=int, default=300)
    ap.add_argument("--self-tokens", type=int, default=5000)
    ap.add_argument("--dump-rows", default=None,
                    help="куда сложить выборки в виде .npy для замера ошибки "
                         "предсказания базовой моделью")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rows = screen(a.paths, a.vocab, a.rows, a.gen_len, a.nights,
                  a.self_tokens, a.dump_rows)
    if not rows:
        raise SystemExit("нечего мерить")
    report(rows, a.rows, a.gen_len)
    if a.json:
        pathlib.Path(a.json).write_text(
            json.dumps(rows, ensure_ascii=False, indent=1, default=float),
            encoding="utf-8")


if __name__ == "__main__":
    main()
