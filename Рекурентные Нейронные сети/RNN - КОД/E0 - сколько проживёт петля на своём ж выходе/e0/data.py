"""
Три набора данных из раздела 4 ТЗ.

  A - "реальный корпус": русская Википедия (энциклопедическая проза).
      Играет роль внешних данных, подмешиваемых в ночную смесь.
  B - "замерочный корпус": новостные статьи (набор Gazeta).
      На нём не обучается ни один режим, по нему считается главная метрика.
  C - набор затравок: фиксированный список начал, зашит в код.

Почему A и B считаются независимыми: разные источники (Википедия против
новостного издания) и разные жанры (энциклопедическая статья против
новостной заметки). Пересечения по документам нет по построению: это
два разных сайта. Полной независимости языка, разумеется, не бывает, но
подгонки под домен обучения при замере не возникает, а именно это и
требовалось исправить в версии 1.1 ТЗ.

Всё скачивается один раз и кладётся в кеш в виде .npy с токенами, потому
что токенизатор RWKV на Python небыстрый, а сессия Kaggle обрывается.
"""
import json
import os
from typing import List, Optional, Tuple

import numpy as np

WIKI_REPO = "wikimedia/wikipedia"
WIKI_DUMP = "20231101"
GAZETA_REPO = "IlyaGusev/gazeta"
# Имя файла не задаётся: набор уже один раз переехал с .jsonl на parquet,
# и жёсткое имя обернулось падением посреди прогона. Спрашиваем список
# файлов у хаба и выбираем сами.
GAZETA_PREFER = ("valid", "test", "train")


# ------------------------------------------------------------------ затравки

SEEDS_RU = [
    "Утро началось не с кофе, а с того, что",
    "В деревне все знали: если сосед",
    "Инструкция по применению. Перед началом работы",
    "Дождь шёл третий день подряд, и дорога",
    "Согласно последним данным, объём производства",
    "Он открыл дверь и увидел",
    "Чтобы приготовить это блюдо, понадобится",
    "Вопрос: почему небо голубое?\nОтвет:",
    "Глава первая. О том, как всё начиналось.",
    "Дорогая Анна,\nпишу тебе из",
    "Основные признаки этого явления следующие:",
    "На собрании обсуждали три вопроса. Первый",
    "Ночью в лесу становится по-настоящему",
    "Экономисты расходятся во мнениях относительно",
    "Ребёнок спросил, откуда берётся",
    "Список необходимых материалов:",
    "Прошлым летом мы поехали на озеро, и там",
    "Учёные обнаружили, что при нагревании",
    "Старик молчал долго, потом сказал:",
    "Погода на завтра: местами",
    "Программа состоит из нескольких частей.",
    "Никто не ожидал, что за один вечер",
    "История этого города начинается с",
    "Если сравнивать два подхода, то первый",
    "Я долго не мог понять, зачем",
    "В отчёте отмечается, что за первое полугодие",
    "Собака лежала у порога и не двигалась.",
    "Теорема утверждает следующее:",
]

SEEDS_EN = [
    "The morning began not with coffee but with",
    "Everyone in the village knew that if the neighbour",
    "Instructions. Before starting work, make sure",
    "It had been raining for three days, and the road",
    "According to the latest figures, output has",
    "He opened the door and saw",
    "To make this dish you will need",
    "Question: why is the sky blue?\nAnswer:",
    "Chapter one. How it all began.",
    "Dear Anna,\nI am writing to you from",
    "The main signs of this phenomenon are as follows:",
    "Three items were discussed at the meeting. The first",
    "At night the forest becomes genuinely",
    "Economists disagree about whether",
    "The child asked where",
    "List of required materials:",
    "Last summer we drove to the lake, and there",
    "Researchers found that when heated,",
    "The old man was silent for a long time, then said:",
    "Tomorrow's weather: scattered",
    "The programme consists of several parts.",
    "Nobody expected that in a single evening",
    "The history of this town begins with",
    "If we compare the two approaches, the first",
    "For a long time I could not understand why",
    "The report notes that in the first half of the year",
    "The dog lay by the doorstep and did not move.",
    "The theorem states the following:",
]


def seeds(lang: str) -> List[str]:
    return SEEDS_RU if lang == "ru" else SEEDS_EN


# ------------------------------------------------------------------ скачивание

def _hf_download(repo_id: str, filename: str, repo_type: str, cache_dir: str) -> str:
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=repo_id, filename=filename,
                           repo_type=repo_type, cache_dir=cache_dir)


def download_checkpoint(repo_id: str, filename: str, cache_dir: str) -> str:
    return _hf_download(repo_id, filename, "model", cache_dir)


def _list_parquet(repo: str, cache_dir: str, must_contain: str = "") -> List[str]:
    from huggingface_hub import list_repo_files
    files = sorted(f for f in list_repo_files(repo, repo_type="dataset")
                   if f.endswith(".parquet") and must_contain in f)
    if not files:
        raise RuntimeError(f"в {repo} нет parquet-файлов"
                           + (f" с подстрокой {must_contain!r}" if must_contain else ""))
    return files


def _read_parquet_texts(repo: str, files: List[str], need_chars: int,
                        cache_dir: str, column: str = "text") -> List[str]:
    import pyarrow.parquet as pq
    out, total = [], 0
    for fn in files:
        path = _hf_download(repo, fn, "dataset", cache_dir)
        table = pq.read_table(path, columns=[column])
        for t in table.column(column).to_pylist():
            if not t or len(t) < 400:
                continue
            out.append(t)
            total += len(t)
            if total >= need_chars:
                return out
    return out


def _wiki_texts(lang: str, need_chars: int, cache_dir: str) -> List[str]:
    """Статьи Википедии. Имена шардов спрашиваем у хаба, а не угадываем:
    их число зависит от языка."""
    files = _list_parquet(WIKI_REPO, cache_dir, must_contain=f"{WIKI_DUMP}.{lang}/")
    return _read_parquet_texts(WIKI_REPO, files, need_chars, cache_dir)


def _gazeta_texts(need_chars: int, cache_dir: str) -> List[str]:
    """Новостные тексты. Берём отложенную часть набора, если она есть:
    она заведомо не участвовала в обучении моделей-суммаризаторов, а нам
    важно только, что это отдельный от Википедии источник."""
    all_files = _list_parquet(GAZETA_REPO, cache_dir)
    files = []
    for key in GAZETA_PREFER:
        files = [f for f in all_files if key in f.lower()]
        if files:
            break
    return _read_parquet_texts(GAZETA_REPO, files or all_files, need_chars, cache_dir)


def _local_texts(path: str, need_chars: int) -> List[str]:
    """Запасной путь: файл или папка с .txt/.jsonl, положенные заказчиком
    в /kaggle/input. Нужен, если интернет в блокноте отключат."""
    files = []
    if os.path.isdir(path):
        for root, _, names in os.walk(path):
            files += [os.path.join(root, n) for n in sorted(names)
                      if n.endswith((".txt", ".jsonl"))]
    else:
        files = [path]
    out, total = [], 0
    for fn in files:
        with open(fn, "r", encoding="utf-8", errors="replace") as f:
            if fn.endswith(".jsonl"):
                for line in f:
                    t = json.loads(line).get("text", "")
                    if len(t) >= 400:
                        out.append(t)
                        total += len(t)
                    if total >= need_chars:
                        return out
            else:
                t = f.read()
                out.append(t)
                total += len(t)
        if total >= need_chars:
            break
    return out


# ------------------------------------------------------------------ токенизация

def _tokenize_to_rows(texts: List[str], tok, n_tokens: int, row_len: int) -> np.ndarray:
    """Склеивает тексты через двойной перевод строки, режет на строки row_len."""
    buf: List[int] = []
    for t in texts:
        buf.extend(tok.encode(t.strip() + "\n\n"))
        if len(buf) >= n_tokens:
            break
    arr = np.asarray(buf[:n_tokens], dtype=np.uint16)
    n_rows = len(arr) // row_len
    if n_rows == 0:
        raise RuntimeError("текста не хватило даже на одну строку")
    return arr[:n_rows * row_len].reshape(n_rows, row_len)


def load_corpus(kind: str, cfg, tok, local_path: Optional[str] = None) -> np.ndarray:
    """kind: 'A' или 'B'. Возвращает массив [строк, длина строки] uint16."""
    row_len = cfg.gen_len if kind == "A" else cfg.ce_block
    n_tokens = cfg.corpus_a_tokens if kind == "A" else cfg.corpus_b_tokens
    cache_dir = os.path.join(cfg.work_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    src = cfg.corpus_a_source if kind == "A" else cfg.corpus_b_source
    name = f"corpus_{kind}_{src}_{cfg.lang}_{n_tokens}_{row_len}.npy"
    cached = os.path.join(cache_dir, name)
    if os.path.exists(cached):
        return np.load(cached)

    # с запасом по символам: на русском в среднем заметно меньше 4 символов
    # на токен, точное значение неизвестно, поэтому берём с большим запасом
    need_chars = n_tokens * 6
    if src == "narrow":
        from . import narrow as NR
        texts = NR.texts(need_chars, seed=cfg.seed)
    elif local_path:
        texts = _local_texts(local_path, need_chars)
    elif kind == "A":
        texts = _wiki_texts(cfg.lang, need_chars, cache_dir)
    else:
        if cfg.lang != "ru":
            raise RuntimeError("замерочный корпус настроен только для русского; "
                               "для другого языка задайте local_path")
        texts = _gazeta_texts(need_chars, cache_dir)
    rows = _tokenize_to_rows(texts, tok, n_tokens, row_len)
    np.save(cached, rows)
    return rows


def corpus_summary(kind: str, rows: np.ndarray) -> str:
    return (f"корпус {kind}: {rows.shape[0]} строк по {rows.shape[1]} токенов "
            f"= {rows.size:,} токенов, разных токенов {len(np.unique(rows))}")
