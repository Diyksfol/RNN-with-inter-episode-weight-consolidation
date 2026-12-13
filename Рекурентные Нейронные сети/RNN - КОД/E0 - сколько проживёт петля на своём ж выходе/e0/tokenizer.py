"""
Токенизатор RWKV World.

Класс RWKV_TOKENIZER взят дословно из BlinkDL/RWKV-LM
(RWKV-v7/rwkv_v7_demo.py, скачано 09-08-2026), потому что расхождение
токенизатора с моделью портит вообще всё: и обучение, и замер CE.
Свой писать нельзя, только брать авторский.

Сверх авторского кода здесь только скачивание файла словаря и
декодирование, устойчивое к обрыву на середине UTF-8 символа
(при порождении такое бывает постоянно).
"""
import ast
import os
import urllib.request


class RWKV_TOKENIZER():
    table: list
    good: list
    wlen: list

    def __init__(self, file_name):
        self.idx2token = {}
        sorted_ = []  # must be already sorted
        lines = open(file_name, "r", encoding="utf-8").readlines()
        for l in lines:
            idx = int(l[:l.index(' ')])
            # Local change: parse only vocabulary literals, never execute a line.
            x = ast.literal_eval(l[l.index(' '):l.rindex(' ')])
            x = x.encode("utf-8") if isinstance(x, str) else x
            assert isinstance(x, bytes)
            assert len(x) == int(l[l.rindex(' '):])
            sorted_ += [x]
            self.idx2token[idx] = x

        self.token2idx = {}
        for k, v in self.idx2token.items():
            self.token2idx[v] = int(k)

        # precompute some tables for fast matching
        self.table = [[[] for j in range(256)] for i in range(256)]
        self.good = [set() for i in range(256)]
        self.wlen = [0 for i in range(256)]

        for i in reversed(range(len(sorted_))):  # reverse order - match longer tokens first
            s = sorted_[i]
            if len(s) >= 2:
                s0 = int(s[0])
                s1 = int(s[1])
                self.table[s0][s1] += [s]
                self.wlen[s0] = max(self.wlen[s0], len(s))
                self.good[s0].add(s1)

    def encodeBytes(self, src: bytes) -> list:
        src_len: int = len(src)
        tokens: list = []
        i: int = 0
        while i < src_len:
            s: bytes = src[i: i + 1]

            if i < src_len - 1:
                s1: int = int(src[i + 1])
                s0: int = int(src[i])
                if s1 in self.good[s0]:
                    sss: bytes = src[i: i + self.wlen[s0]]
                    try:
                        s = next(filter(sss.startswith, self.table[s0][s1]))
                    except Exception:
                        pass
            tokens.append(self.token2idx[s])
            i += len(s)

        return tokens

    def decodeBytes(self, tokens):
        # В файле словаря лежат номера с 1 по 65529, а размер словаря модели
        # 65536. Значит модель МОЖЕТ породить номер, которому не соответствует
        # никакой байт: 0 (в RWKV World это конец документа) и хвост 65530-65535.
        # Падать на этом нельзя: порождение такого номера - нормальное поведение
        # модели, а не ошибка. Разворачиваем их в пустоту.
        return b''.join(self.idx2token.get(int(i), b'') for i in tokens)

    def encode(self, src: str):
        return self.encodeBytes(src.encode("utf-8"))

    def decode(self, tokens):
        # errors='replace': порождённый текст часто обрывается на середине
        # многобайтового символа, падать из-за этого нельзя
        return self.decodeBytes(tokens).decode('utf-8', errors='replace')


def ensure_vocab(path: str, url: str) -> str:
    """Скачивает файл словаря, если его ещё нет. Возвращает путь."""
    if os.path.exists(path) and os.path.getsize(path) > 1_000_000:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    urllib.request.urlretrieve(url, path)
    return path


_CACHE = {}


def get_tokenizer(path: str, url: str) -> RWKV_TOKENIZER:
    if path not in _CACHE:
        ensure_vocab(path, url)
        _CACHE[path] = RWKV_TOKENIZER(path)
    return _CACHE[path]
