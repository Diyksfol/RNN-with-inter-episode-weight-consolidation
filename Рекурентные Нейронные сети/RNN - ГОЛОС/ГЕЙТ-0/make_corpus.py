# -*- coding: utf-8 -*-
"""Корпус образцов ветки ГОЛОС под замер различимости (гейт 0).

Три варианта, каждый меняет ровно одну вещь относительно предыдущего.
Нарезка на окна назначена той же функцией, что уже применялась к корпусам
кандидатам: e0/corpus_screen.py to_rows, gen_len=512, n_rows=256, seed=1.
"""
import random
import numpy as np

from e0 import narrow, tokenizer
from e0.agree import number_words

VOCAB = "rwkv_vocab_v20230424.txt"
GEN_LEN, N_ROWS, SEED = 512, 256, 1
NEED_CHARS = 400_000


def to_rows(ids, n_rows=N_ROWS, gen_len=GEN_LEN, seed=SEED):
    total = ids.shape[0]
    if total < n_rows * gen_len:
        return None
    starts = np.arange(0, total - gen_len, gen_len)
    np.random.default_rng(seed).shuffle(starts)
    return np.stack([ids[s:s + gen_len] for s in starts[:n_rows]]).astype(np.uint16)


def _метка(n):
    """Служебная метка строки. Число словами, как требует канон.

    Форма назывная («Сутки: сорок три»), а не порядковая («день сорок
    третий»): порядковых числительных в словаре ветки нет, а механизм ничего
    не выводит по правилу. Для замера важна меняющаяся величина в постоянной
    позиции, а не окончательная форма метки.
    """
    return "Сутки: %s." % number_words(n, "м")


def corpus_a(need_chars=NEED_CHARS, seed=0):
    """Как есть сегодня: девятнадцать шаблонов, словарь 1006 форм."""
    return narrow.texts(need_chars, seed=seed)


def corpus_b(need_chars=NEED_CHARS, seed=0):
    """A плюс метка суток: величина постоянна внутри абзаца (суток)."""
    rnd = random.Random(seed)
    out, total, day = [], 0, 0
    while total < need_chars:
        day = day % 336 + 1
        m = _метка(day)
        para = " ".join("%s %s" % (m, narrow.sentence(rnd))
                        for _ in range(rnd.randint(4, 9)))
        out.append(para)
        total += len(para) + 2
    return out


def corpus_c(need_chars=NEED_CHARS, seed=0):
    """B, но величина СВОЯ у каждой реплики: верхняя оценка рычага 1.

    Отличается от B ровно одним: частотой смены числа. Шаблоны, словарь и
    позиция метки те же. Отвечает на вопрос, поднимает ли различимость
    уникальный ключ в КАЖДОЙ строке, а не одна метка на день.
    """
    rnd = random.Random(seed)
    out, total = [], 0
    while total < need_chars:
        para = " ".join("%s %s" % (_метка(rnd.randint(1, 336)),
                                   narrow.sentence(rnd))
                        for _ in range(rnd.randint(4, 9)))
        out.append(para)
        total += len(para) + 2
    return out


VARIANTS = [("A", "базовый", corpus_a),
            ("B", "метка-суток-на-день", corpus_b),
            ("C", "метка-своя-в-каждой-реплике", corpus_c)]


def main():
    tok = tokenizer.RWKV_TOKENIZER(VOCAB)
    narrow.self_check(50)
    print("шаблонов %d, словоформ %d\n" % (len(narrow.TEMPLATES),
                                           narrow.form_count()))
    for key, имя, fn in VARIANTS:
        text = "\n\n".join(fn())
        ids = np.array(tok.encode(text), dtype=np.int64)
        rows = to_rows(ids)
        sent = text.count(".")
        path = "corpus-%s-%s.txt" % (key, имя)
        open(path, "w", encoding="utf-8").write(text)
        np.save("rows-%s.npy" % key, rows)
        print("%s %-30s знаков %7d  токенов %7d  реплик %6d  "
              "окон доступно %4d  реплик в окне ~%.0f"
              % (key, имя, len(text), len(ids), sent,
                 len(ids) // GEN_LEN, sent / (len(ids) / GEN_LEN)))
        print("    образец: %s" % text.split("\n\n")[0].split(". ")[0][:110])
    print("\nнарезано окон на вариант: %d по %d токенов" % (N_ROWS, GEN_LEN))


if __name__ == "__main__":
    main()
