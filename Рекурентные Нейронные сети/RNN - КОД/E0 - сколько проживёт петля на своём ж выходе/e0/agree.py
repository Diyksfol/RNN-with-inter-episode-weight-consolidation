# -*- coding: utf-8 -*-
"""
Механизм согласования для речи НПС, радио и писем.

Главный принцип, из которого следует всё остальное:

    МЕХАНИЗМ НИЧЕГО НЕ ВЫВОДИТ ПО ПРАВИЛУ. ОН ТОЛЬКО ИЩЕТ ГОТОВУЮ ФОРМУ.
    Если формы нет в словаре - это ошибка сборки, а не повод догадаться.

Именно поэтому приёмочный тест 1 ("ноль ошибок согласования") достижим:
неправильную форму неоткуда взять, её просто нет. Ошибка возможна только
одна - форма отсутствует, и она падает громко на этапе проверки шаблонов,
до всякого прогона мира.

Ровно два исключения, где правило допущено. Оба чисто числовые, ни одно
не трогает лексику, оба покрыты тестами:
  1. выбор счётной формы по числу (1 / 2 / 5);
  2. запись числа словами.
"""

CASES = ("им", "род", "дат", "вин", "тв", "пр")
NUMBERS = ("ед", "мн")
GENDERS = ("м", "ж", "с")
READY_ROLES = ("где", "куда", "откуда", "когда")


class FormError(Exception):
    """Запрошенной формы нет в словаре. Это дефект словаря или шаблона."""


# --------------------------------------------------------------------------
# существительные
# --------------------------------------------------------------------------

def noun(lex, case, number):
    """Форма существительного. Только поиск."""
    if case not in CASES:
        raise FormError("неизвестный падеж %r" % case)
    if number not in NUMBERS:
        raise FormError("неизвестное число %r" % number)
    forms = lex.get("формы", {}).get(number)
    if not forms:
        raise FormError("у «%s» нет числа «%s» (объявлено: %s)"
                        % (lex["id"], number, sorted(lex.get("формы", {}))))
    if case not in forms:
        raise FormError("у «%s» нет формы %s.%s" % (lex["id"], number, case))
    return forms[case]


def ready(lex, role):
    """
    Готовая связка «предлог + форма»: где / куда / откуда у мест,
    когда у сезонов. Предлог принадлежит слову, а не падежу,
    поэтому вычислять его нечем, он хранится вместе с формой.
    """
    if role not in READY_ROLES:
        raise FormError("неизвестная роль связки %r" % role)
    val = lex.get("связки", {}).get(role)
    if not val:
        raise FormError("у «%s» нет связки «%s»" % (lex["id"], role))
    return val


# --------------------------------------------------------------------------
# прилагательные
# --------------------------------------------------------------------------

def adj(lex, case, number, gender, animate):
    """
    Прилагательное. Род и одушевлённость берутся у существительного,
    с которым оно согласуется, падеж и число задаёт шаблон.
    """
    key = "мн" if number == "мн" else gender
    forms = lex.get("формы", {}).get(key)
    if not forms:
        raise FormError("у «%s» нет набора «%s»" % (lex["id"], key))
    if case not in forms:
        raise FormError("у «%s» нет формы %s.%s" % (lex["id"], key, case))
    val = forms[case]
    if isinstance(val, dict):          # винительный различается по одушевлённости
        k = "одуш" if animate else "неодуш"
        if k not in val:
            raise FormError("у «%s» нет винительного (%s)" % (lex["id"], k))
        return val[k]
    return val


# --------------------------------------------------------------------------
# глаголы прошедшего времени
# --------------------------------------------------------------------------

def verb_present(lex, number):
    """Настоящее время, третье лицо. Род не нужен, только число."""
    forms = lex.get("наст", {})
    if number not in forms:
        raise FormError("у глагола «%s» нет настоящего «%s»" % (lex["id"], number))
    return forms[number]


def verb_past(lex, number, gender):
    key = "мн" if number == "мн" else gender
    forms = lex.get("прош", {})
    if key not in forms:
        raise FormError("у глагола «%s» нет формы «%s»" % (lex["id"], key))
    return forms[key]


# --------------------------------------------------------------------------
# числа: два допущенных правила
# --------------------------------------------------------------------------

def count_key(n):
    """Какая из трёх счётных форм нужна числу n. Чистая арифметика."""
    n = abs(int(n))
    if n % 100 in (11, 12, 13, 14):
        return "5"
    last = n % 10
    if last == 1:
        return "1"
    if last in (2, 3, 4):
        return "2"
    return "5"


def count_form(lex, n):
    key = count_key(n)
    forms = lex.get("счёт")
    if not forms:
        raise FormError("«%s» не считается штуками, счётных форм нет" % lex["id"])
    if key not in forms:
        raise FormError("у «%s» нет счётной формы «%s»" % (lex["id"], key))
    return forms[key]


_UNITS_M = ("ноль", "один", "два", "три", "четыре", "пять", "шесть",
            "семь", "восемь", "девять")
_UNITS_F = ("ноль", "одна", "две", "три", "четыре", "пять", "шесть",
            "семь", "восемь", "девять")
_UNITS_N = ("ноль", "одно", "два", "три", "четыре", "пять", "шесть",
            "семь", "восемь", "девять")
_TEENS = ("десять", "одиннадцать", "двенадцать", "тринадцать", "четырнадцать",
          "пятнадцать", "шестнадцать", "семнадцать", "восемнадцать", "девятнадцать")
_TENS = (None, None, "двадцать", "тридцать", "сорок", "пятьдесят",
         "шестьдесят", "семьдесят", "восемьдесят", "девяносто")
_HUNDREDS = (None, "сто", "двести", "триста", "четыреста", "пятьсот",
             "шестьсот", "семьсот", "восемьсот", "девятьсот")


_THOUSAND = {"1": "тысяча", "2": "тысячи", "5": "тысяч"}


def number_words(n, gender="м"):
    """
    Число словами, именительный падеж, род нужен только единице и двойке.
    Область определения 0..9999. Выше 999 разрешены только круглые тысячи
    (дополнение 4, раздел 2): цены выкупа четвертей круглые по устройству,
    а дробные тысячи не нужны никому.

    «Тысяча» - слово женского рода, считается по общему правилу счётных
    форм, поэтому нового правила не заводит. Считаемое за ней слово встаёт
    в форму «5» автоматически: «тысяча монет», «две тысячи монет».
    """
    n = int(n)
    if not 0 <= n <= 9999:
        raise FormError("число %d вне области определения (0..9999)" % n)
    if n > 999:
        if n % 1000:
            raise FormError("выше 999 разрешены только круглые тысячи, а не %d" % n)
        k = n // 1000
        word = _THOUSAND[count_key(k)]
        return word if k == 1 else number_words(k, "ж") + " " + word
    units = {"м": _UNITS_M, "ж": _UNITS_F, "с": _UNITS_N}[gender]
    parts = []
    h, rest = divmod(n, 100)
    if h:
        parts.append(_HUNDREDS[h])
    if 10 <= rest <= 19:
        parts.append(_TEENS[rest - 10])
    else:
        t, u = divmod(rest, 10)
        if t:
            parts.append(_TENS[t])
        if u or (n == 0 and not parts):
            parts.append(units[u])
    return " ".join(parts)


# --------------------------------------------------------------------------
# сборка по шаблону
# --------------------------------------------------------------------------
#
# Синтаксис слота: {имя|указание}
#
#   {культура|род.мн}        форма существительного
#   {место|где}              связка предлога с формой
#   {сухой|им.мн~культура}   прилагательное: падеж и число из шаблона,
#                            род и одушевлённость от «культура»
#   {подорожать|ед~культура} глагол прошедшего времени: число из шаблона,
#                            род от «культура»
#   {дорожать|наст.мн}       настоящее время, третье лицо
#   {n|числом~культура}      число словами, род от считаемого слова
#   {культура|счёт~n}        счётная форма при числе n
#
# Имена слева от вертикальной черты - это ключи в наборе связей (bind),
# который подаёт сборщик. Значение связи - либо лексема (dict), либо целое.

import re

_SLOT = re.compile(r"\{([^{}|]+)\|([^{}]+)\}")


def _lex(bind, name):
    if name not in bind:
        raise FormError("в шаблоне слот «%s», но связи с таким именем нет" % name)
    return bind[name]


def render(template, bind):
    """Собрать строку шаблона. Любая нехватка формы поднимает FormError."""

    def one(m):
        name, spec = m.group(1), m.group(2)
        item = _lex(bind, name)

        # число словами
        if spec.startswith("числом"):
            gender = "м"
            if "~" in spec:
                ref = _lex(bind, spec.split("~", 1)[1])
                gender = ref.get("род", "м")
            return number_words(item, gender)

        # счётная форма при числе
        if spec.startswith("счёт"):
            if "~" not in spec:
                raise FormError("слот «счёт» без указания числа: %s" % spec)
            n = _lex(bind, spec.split("~", 1)[1])
            return count_form(item, n)

        # настоящее время: числа хватает, род не участвует
        if spec.startswith("наст."):
            number = spec.split(".", 1)[1]
            if number not in NUMBERS:
                raise FormError("неизвестное число «%s»" % number)
            return verb_present(item, number)

        # прилагательное (падеж.число ~ слово) или глагол (число ~ слово)
        if "~" in spec:
            grammar, ref_name = spec.split("~", 1)
            ref = _lex(bind, ref_name)
            if "." in grammar:
                case, number = _split_grammar(grammar)
                return adj(item, case, number, ref.get("род", "м"),
                           ref.get("одуш", False))
            if grammar in NUMBERS:
                return verb_past(item, grammar, ref.get("род", "м"))
            raise FormError("непонятное указание «%s»" % spec)

        # готовая связка (где / куда / откуда / когда)
        if spec in READY_ROLES:
            return ready(item, spec)

        # существительное
        case, number = _split_grammar(spec)
        return noun(item, case, number)

    return _SLOT.sub(one, template)


def _split_grammar(spec):
    if "." not in spec:
        raise FormError("указание «%s» без числа: нужно вида «род.мн»" % spec)
    case, number = spec.split(".", 1)
    if case not in CASES:
        raise FormError("неизвестный падеж «%s»" % case)
    if number not in NUMBERS:
        raise FormError("неизвестное число «%s»" % number)
    return case, number
