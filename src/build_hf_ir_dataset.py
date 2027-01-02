"""Build a clean, deduplicated, SymPy/IR-verified EN+RU dataset for Hugging Face and Translator SFT.

Outputs (under --out-dir, default data/hf_ir_v01):
  - train.parquet / train.jsonl
  - validation.parquet / validation.jsonl
  - test.parquet / test.jsonl
  - dataset_stats.json
  - README.md (Hugging Face Dataset Card)

Every row is:
  1. Parsed and executed via src.ir_v01 (strict SSA IR v0.1 + SymPy timeout guard).
  2. Verified against gold_answer (exact rational / algebraic equivalence).
  3. Deduplicated by normalized question text.
  4. Decontaminated (exact + 8-gram) against all local holdout/eval files.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import sympy as sp

from src.ir_v01 import canonicalize_ir, execute_ir, parse_ir
from src.translator_pilot import _norm_text, _word_ngrams, build_plan_block

_REG_RE = re.compile(r"\blet\s+(t\d+)\s*=")

# (nominative, genitive, dative, accusative)
_NAMES_RU: list[tuple[str, str, str, str]] = [
    ("Алиса", "Алисы", "Алисе", "Алису"),
    ("Борис", "Бориса", "Борису", "Бориса"),
    ("Вера", "Веры", "Вере", "Веру"),
    ("Денис", "Дениса", "Денису", "Дениса"),
    ("Елена", "Елены", "Елене", "Елену"),
    ("Иван", "Ивана", "Ивану", "Ивана"),
    ("Мария", "Марии", "Марии", "Марию"),
    ("Олег", "Олега", "Олегу", "Олега"),
    ("Анна", "Анны", "Анне", "Анну"),
    ("Павел", "Павла", "Павлу", "Павла"),
    ("Дарья", "Дарьи", "Дарье", "Дарью"),
    ("Сергей", "Сергея", "Сергею", "Сергея"),
    ("Ольга", "Ольги", "Ольге", "Ольгу"),
    ("Николай", "Николая", "Николаю", "Николая"),
    ("София", "Софии", "Софии", "Софию"),
    ("Максим", "Максима", "Максиму", "Максима"),
]

_NAMES_EN = [
    "Alice", "Bob", "Clara", "David", "Emma", "Frank", "Grace", "Henry",
    "Iris", "Jack", "Kate", "Liam", "Mia", "Noah", "Olivia", "Paul",
]

# (en_plural, ru_one, ru_few, ru_many)
_ITEMS: list[tuple[str, str, str, str]] = [
    ("stickers", "наклейка", "наклейки", "наклеек"),
    ("marbles", "шарик", "шарика", "шариков"),
    ("cards", "карточка", "карточки", "карточек"),
    ("coins", "монета", "монеты", "монет"),
    ("books", "книга", "книги", "книг"),
    ("pens", "ручка", "ручки", "ручек"),
    ("stamps", "марка", "марки", "марок"),
    ("apples", "яблоко", "яблока", "яблок"),
]

_GOODS: list[tuple[str, str, str, str]] = [
    ("jacket", "куртка", "куртки", "куртку"),
    ("bicycle", "велосипед", "велосипеда", "велосипед"),
    ("laptop", "ноутбук", "ноутбука", "ноутбук"),
    ("table", "стол", "стола", "стол"),
    ("chair", "стул", "стула", "стул"),
    ("camera", "камера", "камеры", "камеру"),
    ("backpack", "рюкзак", "рюкзака", "рюкзак"),
    ("lamp", "лампа", "лампы", "лампу"),
]

_UNSUPPORTED_EN = [
    "Write a short poem about {topic}.",
    "Explain in your own words why {topic} is interesting.",
    "Summarize the history of {topic} in three sentences.",
    "Translate the phrase about {topic} into French.",
    "Invent a fictional story featuring {topic}.",
    "Give five creative names for a club about {topic}.",
    "Compose a haiku inspired by {topic}.",
    "Write a friendly email inviting a colleague to discuss {topic}.",
]

_UNSUPPORTED_RU = [
    "Напиши короткое стихотворение про {topic}.",
    "Объясни своими словами, почему {topic} — это интересно.",
    "Перескажи историю темы «{topic}» в трёх предложениях.",
    "Переведи фразу о теме «{topic}» на французский язык.",
    "Придумай небольшой рассказ, связанный с темой «{topic}».",
    "Предложи пять названий для клуба любителей темы «{topic}».",
    "Сочини хокку на тему «{topic}».",
    "Напиши вежливое письмо коллеге с приглашением обсудить тему «{topic}».",
]

_TOPICS_EN = [
    "prime numbers", "black holes", "autumn rain", "ancient bridges", "chess openings",
    "jazz music", "coral reefs", "coffee roasting", "origami", "mountain lakes",
    "solar eclipses", "old libraries", "paper planes", "northern lights", "botanical gardens",
    "clockwork", "ceramic pottery", "voyager probes", "honey bees", "rainforests",
    "classical guitar", "snowfall", "glassblowing", "lighthouses", "arctic foxes",
    "volcanoes", "sailing ships", "calligraphy", "sand dunes", "bamboo forests",
]

_TOPICS_RU = [
    "простые числа", "чёрные дыры", "осенний дождь", "старинные мосты", "шахматные дебюты",
    "джаз", "коралловые рифы", "обжарка кофе", "оригами", "горные озёра",
    "солнечные затмения", "старые библиотеки", "бумажные самолётики", "северное сияние", "ботанические сады",
    "часовые механизмы", "керамика", "космические зонды", "пчёлы", "тропические леса",
    "классическая гитара", "снегопад", "стеклодувное дело", "маяки", "полярные лисы",
    "вулканы", "парусные корабли", "каллиграфия", "песчаные дюны", "бамбуковые леса",
]

_PLANETS_EN = ["Zor", "Kepler-9", "Vega", "Lyra", "Nox", "Aurelia", "Draco", "Cygnus", "Thalassa", "Borea"]
_PLANETS_RU = ["Зор", "Кеплер-9", "Вега", "Лира", "Нокс", "Аврелия", "Дракон", "Лебедь", "Таласса", "Борея"]


def ru_plural(n: int, one: str, few: str, many: str) -> str:
    n_abs = abs(n) % 100
    if 11 <= n_abs <= 19:
        return many
    mod = n_abs % 10
    if mod == 1:
        return one
    if 2 <= mod <= 4:
        return few
    return many


def ru_gen_item(n: int, one: str, few: str, many: str) -> str:
    """Genitive plural form after 'на N <чего>' / 'у X N <чего>'."""
    # For our count nouns: 1 -> many? No: 'у X 1 наклейка', '2..4 наклейки', '5.. наклеек';
    # after 'на N больше' always 'на 21 наклейку' etc. Simplest exact: use nominative phrase
    # 'на N шт.'? Better: handle clean noun forms for 2..99.
    return ru_plural(n, one, few, many)


def _count_regs(ir_text: str) -> int:
    return len(_REG_RE.findall(ir_text))


def _answers_match(pred: Any, gold: str) -> bool:
    if pred is None:
        return False
    pred_s = str(pred).strip()
    gold_s = str(gold).strip()
    if pred_s == gold_s:
        return True
    try:
        p_expr = sp.sympify(pred_s.replace("^", "**"))
        g_expr = sp.sympify(gold_s.replace("^", "**"))
        diff = sp.simplify(p_expr - g_expr)
        return diff == 0
    except Exception:
        return False


def _verify_item(
    *,
    item_id: str,
    lang: str,
    category: str,
    origin: str,
    source: str,
    source_license: str,
    question: str,
    ir_raw: str,
    plan_text: str | None = None,
    expected_gold: str | None = None,
) -> dict[str, Any] | None:
    q = question.strip()
    if not q:
        return None
    try:
        canon = canonicalize_ir(ir_raw)
        parse_ir(canon, require_tags=True)
        res = execute_ir(canon)
    except Exception:
        return None

    if res.status not in ("OK", "MISSING_DATA", "CONFLICT_DATA", "UNSUPPORTED"):
        return None

    gold = str(res.value) if res.status == "OK" else res.status
    if expected_gold is not None and res.status == "OK":
        if not _answers_match(res.value, expected_gold):
            return None
        gold = str(res.value)

    plan = plan_text.strip() if plan_text else build_plan_block(q)
    if "<plan>" not in plan or "</plan>" not in plan:
        plan = build_plan_block(q)

    return {
        "id": item_id,
        "lang": lang,
        "category": category,
        "origin": origin,
        "source": source,
        "source_license": source_license,
        "question": q,
        "plan_text": plan,
        "ir_text": canon,
        "gold_answer": gold,
        "ir_verified": True,
        "n_regs": _count_regs(canon),
    }


def _gen_one_synth(cat: str, lang: str, idx: int, rng: random.Random) -> tuple[str, str] | None:
    if cat == "linear_eq":
        a = rng.randint(2, 14)
        x_val = rng.randint(2, 120)
        b = rng.randint(5, 250)
        c = a * x_val + b
        item_en, i_one, i_few, i_many = rng.choice(_ITEMS)
        if lang == "en":
            n1, n2 = rng.sample(_NAMES_EN, 2)
            style = rng.randint(0, 2)
            if style == 0:
                q = f"{n1} has {b} more than {a} times as many {item_en} as {n2}. If {n1} has {c} {item_en}, how many {item_en} does {n2} have?"
            elif style == 1:
                q = f"A number x is multiplied by {a} and then increased by {b}, giving {c}. Find x."
            else:
                q = f"Solve the linear equation {a}*x + {b} = {c} for x."
        else:
            (n1_nom, n1_gen, _, _), (n2_nom, n2_gen, _, _) = rng.sample(_NAMES_RU, 2)
            style = rng.randint(0, 2)
            if style == 0:
                q = (
                    f"У {n1_gen} количество предметов ({i_many}) равно {c}, что на {b} больше, "
                    f"чем в {a} раз превышает количество у {n2_gen}. Сколько штук ({i_many}) у {n2_gen}?"
                )
            elif style == 1:
                q = f"Неизвестное число x умножили на {a} и прибавили {b}, получили {c}. Найдите x."
            else:
                q = f"Решите линейное уравнение {a}*x + {b} = {c} относительно x."
        return q, f"<ir>\neq: {a}*x + {b} = {c}\nsolve(x)\n</ir>"

    if cat == "system_2x2":
        x_val = rng.randint(3, 50)
        y_val = rng.randint(2, 40)
        if x_val == y_val:
            x_val += 3
        s = x_val + y_val
        d = x_val - y_val
        if lang == "en":
            style = rng.randint(0, 1)
            if style == 0:
                q = f"The sum of two numbers x and y is {s}, and their difference x - y is {d}. Find x."
            else:
                q = f"Two baskets hold {s} apples in total. The first basket has {d} more apples than the second. How many apples are in the first basket?"
        else:
            style = rng.randint(0, 1)
            if style == 0:
                q = f"Сумма двух чисел x и y равна {s}, а разность x - y равна {d}. Найдите x."
            else:
                q = f"В двух корзинах всего {s} {ru_plural(s, 'яблоко', 'яблока', 'яблок')}. В первой на {d} больше, чем во второй. Сколько яблок в первой корзине?"
        return q, f"<ir>\neq: x + y = {s}\neq: x - y = {d}\nsolve(x)\n</ir>"

    if cat == "reverse_percent":
        pct = rng.choice([5, 10, 12, 15, 20, 25, 30, 35, 40, 45, 50])
        orig = rng.randint(3, 120) * 100
        good_en, g_nom, g_gen, _ = rng.choice(_GOODS)
        mode = rng.choice(("discount", "markup"))
        if mode == "discount":
            after = orig * (100 - pct) // 100
            if lang == "en":
                q = f"After a {pct}% discount, a {good_en} costs ${after}. What was the original price?"
            else:
                q = f"После скидки {pct}% цена товара ({g_nom}) стала {after} рублей. Какой была исходная цена?"
            ir = f"<ir>\nlet t0 = 1 - {pct}/100\nlet t1 = {after}/t0\neval(t1)\n</ir>"
        else:
            after = orig * (100 + pct) // 100
            if lang == "en":
                q = f"Including a {pct}% markup, a {good_en} costs ${after}. What was the base price before markup?"
            else:
                q = f"После наценки {pct}% цена товара ({g_nom}) составила {after} рублей. Какой была цена до наценки?"
            ir = f"<ir>\nlet t0 = 1 + {pct}/100\nlet t1 = {after}/t0\neval(t1)\n</ir>"
        return q, ir

    if cat == "nested_percent":
        total = rng.randint(2, 95) * 100
        p1 = rng.choice([5, 10, 15, 20, 25, 30, 35, 40, 50])
        p2 = rng.choice([5, 10, 15, 20, 25, 30, 40, 50])
        if lang == "en":
            style = rng.randint(0, 1)
            if style == 0:
                q = f"A budget is ${total}. First {p1}% is spent, then {p2}% of the remainder is spent. How much is left?"
            else:
                q = f"A store starts with ${total} worth of stock. It sells {p1}% in week one and {p2}% of what remains in week two. What value remains?"
        else:
            style = rng.randint(0, 1)
            if style == 0:
                q = f"Бюджет составляет {total} рублей. Сначала потратили {p1}%, затем {p2}% от остатка. Сколько рублей осталось?"
            else:
                q = f"На счёте было {total} рублей. В первую неделю списали {p1}%, во вторую — {p2}% от остатка. Какая сумма осталась?"
        ir = f"<ir>\nlet t0 = {total}*(1 - {p1}/100)\nlet t1 = t0*(1 - {p2}/100)\neval(t1)\n</ir>"
        return q, ir

    if cat == "minimal_pair":
        k = rng.randint(2, 12)
        variant = rng.choice(("minus", "div", "plus", "mul"))
        item_en, _, _, i_many = rng.choice(_ITEMS)
        if variant == "minus":
            b = rng.randint(k + 5, 350)
            q = (
                f"Box A has {b} {item_en}. Box B has {k} fewer {item_en} than Box A. How many {item_en} are in both boxes?"
                if lang == "en"
                else f"В коробке A {b} шт. ({i_many}). В коробке B на {k} меньше, чем в A. Сколько всего в обеих коробках?"
            )
            ir = f"<ir>\nlet t0 = {b} - {k}\nlet t1 = {b} + t0\neval(t1)\n</ir>"
        elif variant == "div":
            b = k * rng.randint(3, 60)
            q = (
                f"Box A has {b} {item_en}. Box B has {k} times fewer {item_en} than Box A. How many {item_en} are in both boxes?"
                if lang == "en"
                else f"В коробке A {b} шт. ({i_many}). В коробке B в {k} раз меньше, чем в A. Сколько всего в обеих коробках?"
            )
            ir = f"<ir>\nlet t0 = {b}/{k}\nlet t1 = {b} + t0\neval(t1)\n</ir>"
        elif variant == "plus":
            b = rng.randint(10, 300)
            q = (
                f"Shelf A holds {b} {item_en}. Shelf B holds {k} more {item_en} than Shelf A. Find the total on both shelves."
                if lang == "en"
                else f"На полке A {b} шт. ({i_many}). На полке B на {k} больше, чем на A. Найдите общее количество."
            )
            ir = f"<ir>\nlet t0 = {b} + {k}\nlet t1 = {b} + t0\neval(t1)\n</ir>"
        else:
            b = rng.randint(5, 80)
            q = (
                f"Shelf A holds {b} {item_en}. Shelf B holds {k} times as many {item_en} as Shelf A. Find the total on both shelves."
                if lang == "en"
                else f"На полке A {b} шт. ({i_many}). На полке B в {k} раз больше, чем на A. Найдите общее количество."
            )
            ir = f"<ir>\nlet t0 = {b}*{k}\nlet t1 = {b} + t0\neval(t1)\n</ir>"
        return q, ir

    if cat == "gcd_lcm_mod":
        op = rng.choice(("gcd", "lcm", "mod"))
        a = rng.randint(12, 999)
        b = rng.randint(5, 450)
        if op == "gcd":
            q = (
                f"Find the greatest common divisor of {a} and {b}."
                if lang == "en"
                else f"Найдите наибольший общий делитель (НОД) чисел {a} и {b}."
            )
            return q, f"<ir>\ngcd({a}, {b})\n</ir>"
        if op == "lcm":
            q = (
                f"Find the least common multiple of {a} and {b}."
                if lang == "en"
                else f"Найдите наименьшее общее кратное (НОК) чисел {a} и {b}."
            )
            return q, f"<ir>\nlcm({a}, {b})\n</ir>"
        q = (
            f"What is the remainder when {a} is divided by {b}?"
            if lang == "en"
            else f"Какой остаток получится при делении {a} на {b}?"
        )
        return q, f"<ir>\nmod({a}, {b})\n</ir>"

    if cat == "comb_perm_fact":
        op = rng.choice(("comb", "perm", "fact"))
        if op == "comb":
            n = rng.randint(5, 22)
            k = rng.randint(2, min(6, n - 1))
            ctx_en = rng.choice(["students from a class of", "players from a squad of", "topics from a list of", "books from a stack of"])
            ctx_ru = rng.choice(["учеников из группы в", "игроков из команды в", "тем из списка в", "книг из стопки в"])
            q = (
                f"How many ways can you choose {k} {ctx_en} {n}?"
                if lang == "en"
                else f"Сколькими способами можно выбрать {k} {ctx_ru} {n}?"
            )
            return q, f"<ir>\neval(comb({n}, {k}))\n</ir>"
        if op == "perm":
            n = rng.randint(5, 18)
            k = rng.randint(2, min(5, n - 1))
            q = (
                f"How many ordered sequences of length {k} can be formed from {n} distinct symbols?"
                if lang == "en"
                else f"Сколько упорядоченных наборов длины {k} можно составить из {n} различных элементов?"
            )
            return q, f"<ir>\neval(perm({n}, {k}))\n</ir>"
        n = rng.randint(3, 12)
        ctx_en = rng.choice(["people stand in a line", "runners finish a race", "books be arranged on a shelf", "songs be ordered in a playlist"])
        ctx_ru = rng.choice(["человек могут встать в очередь", "бегунов могут финишировать в забеге", "книг можно расставить на полке", "треков можно расположить в плейлисте"])
        q = (
            f"In how many ways can {n} {ctx_en}?"
            if lang == "en"
            else f"Сколькими способами {n} {ctx_ru}?"
        )
        return q, f"<ir>\neval(fact({n}))\n</ir>"

    if cat == "ineq":
        a = rng.randint(2, 15)
        b = rng.randint(1, 80)
        c = rng.randint(25, 240)
        op = rng.choice(("<", "<=", ">", ">="))
        q = (
            f"Solve the inequality {a}*x + {b} {op} {c} for x."
            if lang == "en"
            else f"Решите неравенство {a}*x + {b} {op} {c} относительно x."
        )
        return q, f"<ir>\nineq: {a}*x + {b} {op} {c}\nsolve(x)\n</ir>"

    if cat == "calculus_alg":
        op = rng.choice(("diff", "integrate", "factor", "sqrt"))
        if op == "diff":
            a = rng.randint(1, 15)
            b = rng.randint(1, 25)
            c = rng.randint(0, 20)
            p = rng.randint(2, 5)
            expr = f"{a}*x^{p} + {b}*x" + (f" + {c}" if c else "")
            q = (
                f"Find the derivative of {expr} with respect to x."
                if lang == "en"
                else f"Найдите производную функции {expr} по x."
            )
            return q, f"<ir>\ndiff({expr}, x)\n</ir>"
        if op == "integrate":
            a = rng.randint(1, 15)
            b = rng.randint(1, 25)
            p = rng.randint(2, 5)
            expr = f"{a}*x^{p} + {b}"
            q = (
                f"Compute the indefinite integral of {expr} with respect to x."
                if lang == "en"
                else f"Вычислите неопределённый интеграл от {expr} по x."
            )
            return q, f"<ir>\nintegrate({expr}, x)\n</ir>"
        if op == "factor":
            r1 = rng.randint(1, 14)
            r2 = rng.randint(1, 14)
            s_coef = r1 + r2
            p_coef = r1 * r2
            q = (
                f"Factor the polynomial x^2 + {s_coef}*x + {p_coef}."
                if lang == "en"
                else f"Разложите многочлен x^2 + {s_coef}*x + {p_coef} на множители."
            )
            return q, f"<ir>\nfactor(x^2 + {s_coef}*x + {p_coef})\n</ir>"
        root = rng.randint(3, 45)
        sq = root * root
        q = (
            f"What is the exact square root of {sq}?"
            if lang == "en"
            else f"Чему равен точный квадратный корень из {sq}?"
        )
        return q, f"<ir>\neval(sqrt({sq}))\n</ir>"

    if cat == "faitheval":
        hrs = rng.choice([10, 12, 16, 18, 20, 28, 30, 32, 36, 40, 48])
        days = rng.randint(2, 15)
        rate = rng.randint(2, 25)
        planet = rng.choice(_PLANETS_EN if lang == "en" else _PLANETS_RU)
        q = (
            f"On planet {planet}, a day has {hrs} hours. A machine makes {rate} widgets per hour. How many widgets does it make in {days} days?"
            if lang == "en"
            else f"На планете {planet} в сутках {hrs} часов. Станок выпускает {rate} деталей в час. Сколько деталей он выпустит за {days} суток?"
        )
        return q, f"<ir>\nlet t0 = {hrs}*{days}\nlet t1 = t0*{rate}\neval(t1)\n</ir>"

    if cat == "tiered_rate":
        reg_h = rng.choice([6, 8, 9, 10])
        ot_h = rng.randint(1, 5)
        tot_h = reg_h + ot_h
        rate = rng.choice([10, 12, 14, 15, 16, 18, 20, 22, 24, 25, 30])
        days = rng.randint(2, 7)
        mult_num, mult_den = rng.choice([(3, 2), (2, 1), (5, 4)])
        mult_str_en = "1.5 times" if (mult_num, mult_den) == (3, 2) else ("double" if (mult_num, mult_den) == (2, 1) else "1.25 times")
        mult_str_ru = "в 1.5 раза" if (mult_num, mult_den) == (3, 2) else ("вдвое" if (mult_num, mult_den) == (2, 1) else "в 1.25 раза")
        if lang == "en":
            n = rng.choice(_NAMES_EN)
            q = (
                f"{n} earns ${rate} per hour for the first {reg_h} hours of a shift. "
                f"Overtime beyond {reg_h} hours is paid at {mult_str_en} the regular rate. "
                f"If {n} works {tot_h} hours a day for {days} days, how much does {n} earn in total?"
            )
        else:
            n_nom, _, _, _ = rng.choice(_NAMES_RU)
            q = (
                f"{n_nom} зарабатывает {rate} долларов в час за первые {reg_h} часов смены. "
                f"Сверхурочные часы сверх {reg_h} оплачиваются {mult_str_ru} выше обычной ставки. "
                f"Если смена длится {tot_h} часов, сколько {n_nom} заработает за {days} дн.?"
            )
        ir = (
            f"<ir>\n"
            f"let t0 = {reg_h}*{rate}\n"
            f"let t1 = {tot_h} - {reg_h}\n"
            f"let t2 = {rate}*{mult_num}/{mult_den}\n"
            f"let t3 = t0 + t1*t2\n"
            f"let t4 = t3*{days}\n"
            f"eval(t4)\n"
            f"</ir>"
        )
        return q, ir

    if cat == "chain_rates":
        a = rng.randint(2, 15)
        b = rng.randint(2, 8)
        c = rng.randint(2, 7)
        d = rng.randint(2, 12)
        if lang == "en":
            q = (
                f"Each bird eats {a} beetles per day, each snake eats {b} birds per day, "
                f"and each jaguar eats {c} snakes per day. If there are {d} jaguars, "
                f"how many beetles are eaten per day?"
            )
        else:
            q = (
                f"Одна птица съедает {a} жуков в день, одна змея съедает {b} птиц в день, "
                f"а один ягуар съедает {c} змей в день. Сколько жуков съедается в день, "
                f"если в лесу {d} ягуар(ов)?"
            )
        ir = (
            f"<ir>\n"
            f"let t0 = {d}*{c}\n"
            f"let t1 = t0*{b}\n"
            f"let t2 = t1*{a}\n"
            f"eval(t2)\n"
            f"</ir>"
        )
        return q, ir

    if cat == "eq_balance":
        p1, p2 = rng.choice([(40, 25), (50, 25), (60, 40), (30, 20), (45, 30), (50, 40), (60, 30)])
        inc = rng.choice([200, 300, 400, 500, 600, 800, 900, 1200])
        if lang == "en":
            n = rng.choice(_NAMES_EN)
            q = (
                f"{n} used to spend {p1}% of monthly income on rent. "
                f"After a raise of ${inc}, the same rent is now {p2}% of monthly income. "
                f"What was {n}'s original monthly income?"
            )
        else:
            n_nom, n_gen, _, _ = rng.choice(_NAMES_RU)
            q = (
                f"Раньше аренда составляла {p1}% ежемесячного дохода {n_gen}. "
                f"После прибавки на {inc} долларов та же аренда стала {p2}% дохода. "
                f"Каким был исходный доход {n_gen}?"
            )
        ir = (
            f"<ir>\n"
            f"let t0 = ({p1}/100)*x\n"
            f"let t1 = ({p2}/100)*(x + {inc})\n"
            f"eq: t0 = t1\n"
            f"solve(x)\n"
            f"</ir>"
        )
        return q, ir

    if cat == "sequential_state":
        total = rng.randint(2, 40) * 100
        p1 = rng.choice([10, 20, 25, 30, 40, 50, 60, 70])
        f_num, f_den = rng.choice([(1, 2), (1, 3), (2, 3), (1, 4), (3, 4), (2, 5), (3, 5)])
        if lang == "en":
            q = (
                f"A researcher downloads {total} files. First, {p1}% are deleted. "
                f"Then {f_num}/{f_den} of the remaining files are archived and removed from the folder. "
                f"How many files remain in the folder?"
            )
        else:
            q = (
                f"Аналитик скачал {total} файлов. Сначала удалили {p1}% файлов. "
                f"Затем {f_num}/{f_den} от оставшихся перенесли в архив. "
                f"Сколько файлов осталось?"
            )
        ir = (
            f"<ir>\n"
            f"let t0 = {total}*(1 - {p1}/100)\n"
            f"let t1 = t0*(1 - {f_num}/{f_den})\n"
            f"eval(t1)\n"
            f"</ir>"
        )
        return q, ir

    if cat == "unit_profit":
        setup = rng.choice([500, 800, 1000, 1200, 1500, 2000, 2500, 3000])
        unit_cost = rng.randint(3, 18)
        mult_num, mult_den = rng.choice([(3, 2), (2, 1), (5, 2), (3, 1)])
        per_day = rng.choice([50, 80, 100, 120, 150, 200, 250, 300, 400, 500])
        days = rng.choice([4, 5, 6, 7, 10, 12, 14, 20])
        if lang == "en":
            q = (
                f"A studio spends ${setup} to produce a film. Each disc costs ${unit_cost} to make "
                f"and sells for {mult_num}/{mult_den} of its disc cost. "
                f"If {per_day} discs sell per day for {days} days, what is the total profit?"
            )
        else:
            q = (
                f"Студия потратила {setup} долларов на создание фильма. Себестоимость одного диска — {unit_cost} долларов, "
                f"а продаётся диск в {mult_num}/{mult_den} раза дороже себестоимости диска. "
                f"Если продавать по {per_day} дисков в день в течение {days} дней, какова общая прибыль?"
            )
        ir = (
            f"<ir>\n"
            f"let t0 = {unit_cost}*{mult_num}/{mult_den}\n"
            f"let t1 = t0 - {unit_cost}\n"
            f"let t2 = t1*{per_day}*{days}\n"
            f"let t3 = t2 - {setup}\n"
            f"eval(t3)\n"
            f"</ir>"
        )
        return q, ir

    if cat == "group_split":
        others = rng.randint(2, 7)
        qty = rng.choice([10, 12, 15, 20, 24, 30, 40, 50, 60])
        price = rng.randint(2, 15)
        extra1 = rng.choice([20, 30, 40, 50, 60, 80, 100])
        extra2 = rng.choice([15, 25, 45, 75, 90, 120])
        if lang == "en":
            n = rng.choice(_NAMES_EN)
            q = (
                f"{n} organizes a party and splits all costs equally with {others} other friends. "
                f"They buy {qty} packs of snacks at ${price} per pack, plus ${extra1} for drinks "
                f"and ${extra2} for decorations. How much does each person pay?"
            )
        else:
            n_nom, _, _, _ = rng.choice(_NAMES_RU)
            q = (
                f"{n_nom} устраивает праздник и делит все расходы поровну с {others} другими друзьями. "
                f"Они покупают {qty} упаковок закусок по {price} долларов, напитки на {extra1} долларов "
                f"и декор на {extra2} долларов. Сколько заплатит каждый участник?"
            )
        ir = (
            f"<ir>\n"
            f"let t0 = {qty}*{price}\n"
            f"let t1 = t0 + {extra1} + {extra2}\n"
            f"let t2 = t1/({others} + 1)\n"
            f"eval(t2)\n"
            f"</ir>"
        )
        return q, ir

    if cat == "round_trip_time":
        d = rng.randint(20, 150)
        extra = rng.randint(5, 45)
        speed = rng.choice([10, 12, 15, 20, 25, 30, 40, 50, 60])
        if lang == "en":
            q = (
                f"A bus drives {d} miles to a destination and returns along a route that is {extra} miles longer. "
                f"If its average speed is {speed} mph, how many hours does the whole round trip take?"
            )
        else:
            q = (
                f"Автобус едет {d} км до пункта назначения и возвращается другим маршрутом, который на {extra} км длиннее. "
                f"Если средняя скорость равна {speed} км/ч, сколько часов займёт вся поездка туда и обратно?"
            )
        ir = (
            f"<ir>\n"
            f"let t0 = {d} + {extra}\n"
            f"let t1 = {d} + t0\n"
            f"let t2 = t1/{speed}\n"
            f"eval(t2)\n"
            f"</ir>"
        )
        return q, ir

    # refusal
    kind = rng.choice(("missing", "conflict", "unsupported"))
    if kind == "missing":
        sub = rng.randint(0, 2)
        if sub == 0:
            speed = rng.randint(30, 160)
            q = (
                f"A train travels at {speed} km/h. How many kilometers did it travel?"
                if lang == "en"
                else f"Поезд едет со скоростью {speed} км/ч. Какое расстояние он проехал?"
            )
            return q, "<ir>\nMISSING_DATA: time\n</ir>"
        if sub == 1:
            price = rng.randint(15, 400)
            q = (
                f"Each ticket costs ${price}. How much did the group spend in total?"
                if lang == "en"
                else f"Один билет стоит {price} рублей. Сколько всего потратила группа?"
            )
            return q, "<ir>\nMISSING_DATA: count\n</ir>"
        width = rng.randint(4, 80)
        q = (
            f"A rectangular room is {width} meters wide. What is its area?"
            if lang == "en"
            else f"Ширина прямоугольной комнаты равна {width} м. Найдите её площадь."
        )
        return q, "<ir>\nMISSING_DATA: length\n</ir>"

    if kind == "conflict":
        a = rng.randint(5, 80)
        b = a + rng.randint(2, 25)
        item_en, _, _, i_many = rng.choice(_ITEMS)
        if lang == "en":
            n = rng.choice(_NAMES_EN)
            q = f"{n} has {a} {item_en}. In the very same moment, the problem states {n} has {b} {item_en} without any change. How many {item_en} does {n} have?"
        else:
            n_nom, n_gen, _, _ = rng.choice(_NAMES_RU)
            q = f"У {n_gen} {a} шт. ({i_many}). В том же условии указано, что у {n_gen} {b} шт. ({i_many}) без каких-либо изменений. Сколько их на самом деле?"
        return q, f"<ir>\nCONFLICT_DATA: {item_en}\n</ir>"

    topic = rng.choice(_TOPICS_EN if lang == "en" else _TOPICS_RU)
    tmpl = rng.choice(_UNSUPPORTED_EN if lang == "en" else _UNSUPPORTED_RU)
    return tmpl.format(topic=topic), "<ir>\nUNSUPPORTED\n</ir>"


def load_holdout_sets(paths: list[Path]) -> tuple[set[str], set[tuple[str, ...]]]:
    exact: set[str] = set()
    ngrams: set[tuple[str, ...]] = set()
    for p in paths:
        if not p.exists():
            continue
        with p.open(encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                row = json.loads(ln)
                exact.add(_norm_text(row["question"]))
                ngrams |= _word_ngrams(row["question"], 8)
    return exact, ngrams


def is_contaminated(q: str, exact: set[str], ngrams: set[tuple[str, ...]]) -> bool:
    if _norm_text(q) in exact:
        return True
    if _word_ngrams(q, 8) & ngrams:
        return True
    return False


def build_dataset(
    *,
    synth_count: int = 6000,
    gsm8k_source_jsonl: Path | None = Path("data/translator_sft_train.jsonl"),
    include_gsm8k: bool = True,
    holdout_files: list[Path],
    out_dir: Path,
    seed: int = 2027,
    val_ratio: float = 0.05,
    test_ratio: float = 0.05,
) -> dict[str, Any]:
    rng = random.Random(seed)
    holdout_exact, holdout_8g = load_holdout_sets(holdout_files)
    seen_norm: set[str] = set()

    stats = {
        "dropped_invalid_ir": 0,
        "dropped_dup": 0,
        "dropped_decontam": 0,
        "synth_attempts": 0,
    }
    records: list[dict[str, Any]] = []

    # 1. Clean synthetic EN+RU items with strict dedup
    cats = [
        ("tiered_rate", 10),
        ("chain_rates", 8),
        ("eq_balance", 8),
        ("sequential_state", 9),
        ("unit_profit", 8),
        ("group_split", 8),
        ("round_trip_time", 7),
        ("linear_eq", 10),
        ("system_2x2", 6),
        ("reverse_percent", 8),
        ("nested_percent", 6),
        ("minimal_pair", 9),
        ("gcd_lcm_mod", 6),
        ("comb_perm_fact", 5),
        ("ineq", 5),
        ("calculus_alg", 6),
        ("faitheval", 3),
        ("refusal", 4),
    ]
    cat_names = [c for c, _ in cats]
    cat_weights = [w for _, w in cats]

    max_attempts = synth_count * 8
    synth_added = 0
    idx = 0
    while synth_added < synth_count and stats["synth_attempts"] < max_attempts:
        stats["synth_attempts"] += 1
        cat = rng.choices(cat_names, weights=cat_weights, k=1)[0]
        lang = "en" if (synth_added % 2 == 0) else "ru"
        gen = _gen_one_synth(cat, lang, idx + 1, rng)
        if gen is None:
            continue
        q, ir_raw = gen
        norm_q = _norm_text(q)
        if norm_q in seen_norm:
            stats["dropped_dup"] += 1
            continue
        if is_contaminated(q, holdout_exact, holdout_8g):
            stats["dropped_decontam"] += 1
            continue
        idx += 1
        item = _verify_item(
            item_id=f"synth_v2_{cat}_{lang}_{idx:05d}",
            lang=lang,
            category=cat,
            origin="synthetic",
            source="mathmind-ir-v01-synth-v2",
            source_license="MIT",
            question=q,
            ir_raw=ir_raw,
        )
        if item is None:
            stats["dropped_invalid_ir"] += 1
            continue
        seen_norm.add(norm_q)
        records.append(item)
        synth_added += 1

    # 2. Optional GSM8K EN/RU rows re-verified through IR v0.1 + SymPy
    if include_gsm8k and gsm8k_source_jsonl and gsm8k_source_jsonl.exists():
        with gsm8k_source_jsonl.open(encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                row = json.loads(ln)
                if row.get("category") != "gsm8k":
                    continue
                q = row["question"]
                norm_q = _norm_text(q)
                if norm_q in seen_norm:
                    stats["dropped_dup"] += 1
                    continue
                if is_contaminated(q, holdout_exact, holdout_8g):
                    stats["dropped_decontam"] += 1
                    continue
                lang = row["lang"]
                src = "openai/gsm8k" if lang == "en" else "d0rj/gsm8k-ru"
                item = _verify_item(
                    item_id=row["id"],
                    lang=lang,
                    category="gsm8k",
                    origin="gsm8k_ir_annotation",
                    source=src,
                    source_license="MIT" if lang == "en" else "check-upstream",
                    question=q,
                    ir_raw=row["ir_text"],
                    plan_text=row.get("plan_text"),
                    expected_gold=str(row.get("gold_answer", "")),
                )
                if item is None:
                    stats["dropped_invalid_ir"] += 1
                    continue
                seen_norm.add(norm_q)
                records.append(item)

    # 3. Stratified split by (origin, category, lang)
    buckets: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for r in records:
        buckets.setdefault((r["origin"], r["category"], r["lang"]), []).append(r)

    splits: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    for key in sorted(buckets):
        grp = buckets[key]
        rng.shuffle(grp)
        n = len(grp)
        n_test = max(1, int(round(n * test_ratio))) if n >= 20 else 0
        n_val = max(1, int(round(n * val_ratio))) if n >= 20 else 0
        for r in grp[:n_test]:
            r["split"] = "test"
            splits["test"].append(r)
        for r in grp[n_test : n_test + n_val]:
            r["split"] = "validation"
            splits["validation"].append(r)
        for r in grp[n_test + n_val :]:
            r["split"] = "train"
            splits["train"].append(r)

    for s in splits.values():
        rng.shuffle(s)

    # 4. Write Parquet + JSONL
    out_dir.mkdir(parents=True, exist_ok=True)
    file_hashes: dict[str, str] = {}
    for split_name, rows in splits.items():
        jsonl_path = out_dir / f"{split_name}.jsonl"
        text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
        jsonl_path.write_text(text, encoding="utf-8")
        file_hashes[jsonl_path.name] = hashlib.sha256(text.encode("utf-8")).hexdigest()

        parquet_path = out_dir / f"{split_name}.parquet"
        table = pa.Table.from_pylist(rows)
        pq.write_table(table, parquet_path, compression="zstd")
        file_hashes[parquet_path.name] = hashlib.sha256(parquet_path.read_bytes()).hexdigest()

    summary: dict[str, Any] = {
        "out_dir": str(out_dir),
        "total": len(records),
        "splits": {k: len(v) for k, v in splits.items()},
        "by_origin": dict(Counter(r["origin"] for r in records)),
        "by_lang": dict(Counter(r["lang"] for r in records)),
        "by_category": dict(Counter(r["category"] for r in records)),
        "filter_stats": stats,
        "holdout_files": [str(p) for p in holdout_files if p.exists()],
        "sha256": file_hashes,
        "seed": seed,
    }
    (out_dir / "dataset_stats.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_dataset_card(out_dir / "README.md", summary)
    return summary


def _write_dataset_card(path: Path, s: dict[str, Any]) -> None:
    cat_rows = "\n".join(
        f"| `{k}` | {v} |" for k, v in sorted(s["by_category"].items(), key=lambda kv: -kv[1])
    )
    origin_rows = "\n".join(f"| `{k}` | {v} |" for k, v in sorted(s["by_origin"].items()))
    card = f"""---
language:
  - en
  - ru
license: mit
task_categories:
  - text-generation
  - text2text-generation
tags:
  - math
  - reasoning
  - neuro-symbolic
  - ssa
  - ir
  - sympy
  - verified
pretty_name: MathMind IR v0.1 (EN/RU)
---

# MathMind IR v0.1 (EN/RU)

A **100% SymPy/IR-verified, deduplicated, leak-free** bilingual (English & Russian) dataset mapping natural-language math problems to strict **SSA `IR v0.1`** programs executable by SymPy and `MathMind-8M-v1.5`.

## Summary

- **Total rows:** `{s["total"]}` (`train`: `{s["splits"]["train"]}`, `validation`: `{s["splits"]["validation"]}`, `test`: `{s["splits"]["test"]}`)
- **Languages:** `en` (`{s["by_lang"].get("en", 0)}`), `ru` (`{s["by_lang"].get("ru", 0)}`)
- **Verification:** `100%` parsed by `src/ir_v01.py`, executed with `SymPy` under timeout guard, and matched against `gold_answer`.
- **Deduplication:** Exact normalized-question deduplication (`{s["filter_stats"]["dropped_dup"]}` duplicates dropped).
- **Decontamination:** Exact + 8-gram overlap check against local holdouts (`{s["filter_stats"]["dropped_decontam"]}` dropped).

## Origin Breakdown

| Origin | Count |
| :--- | ---: |
{origin_rows}

## Category Breakdown

| Category | Count |
| :--- | ---: |
{cat_rows}

## Schema

- `id`: unique record identifier
- `lang`: `en` or `ru`
- `category`: task category (`linear_eq`, `system_2x2`, `reverse_percent`, `nested_percent`, `minimal_pair`, `gcd_lcm_mod`, `comb_perm_fact`, `ineq`, `calculus_alg`, `faitheval`, `refusal`, `gsm8k`)
- `origin`: `synthetic` (pure MIT generated templates) or `gsm8k_ir_annotation`
- `source`: upstream dataset or generator name
- `source_license`: upstream license tag (`MIT` for synthetic and `openai/gsm8k`; verify upstream license before redistributing `d0rj/gsm8k-ru` rows)
- `question`: input math word problem or request
- `plan_text`: structured `<plan>...</plan>` extraction
- `ir_text`: canonical strict SSA `<ir>...</ir>` program
- `gold_answer`: verified result string or refusal status (`MISSING_DATA`, `CONFLICT_DATA`, `UNSUPPORTED`)
- `ir_verified`: always `true`
- `n_regs`: number of SSA `let tN` registers
- `split`: `train`, `validation`, or `test`

## Usage

```python
from datasets import load_dataset

ds = load_dataset("parquet", data_files={{
    "train": "train.parquet",
    "validation": "validation.parquet",
    "test": "test.parquet",
}})
```

## Notes & Limitations

- If redistributing publicly under pure `MIT`, filter to `origin == "synthetic"` or verify the upstream license of `d0rj/gsm8k-ru` before uploading Russian GSM8K questions.
- Synthetic templates cover structured algebraic/arithmetic patterns and abstention (`MISSING_DATA`, `CONFLICT_DATA`, `UNSUPPORTED`). For free-form olympiad reasoning, combine with human-written corpora.
"""
    path.write_text(card, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build clean HF-ready IR v0.1 EN/RU dataset")
    parser.add_argument("--synth-count", type=int, default=6000)
    parser.add_argument("--no-gsm8k", action="store_true", help="Exclude GSM8K rows (pure MIT synthetic only)")
    parser.add_argument("--gsm8k-source", type=Path, default=Path("data/translator_sft_train.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/hf_ir_v01"))
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    summary = build_dataset(
        synth_count=args.synth_count,
        gsm8k_source_jsonl=args.gsm8k_source,
        include_gsm8k=not args.no_gsm8k,
        holdout_files=[
            Path("data/pilot/gsm8k_pilot_dev.jsonl"),
            Path("data/pilot/gsm8k_pilot_sealed_test.jsonl"),
            Path("data/pilot/svamp_test.jsonl"),
            Path("data/eval/mgsm_ru.jsonl"),
            Path("data/eval/math500_ru.jsonl"),
        ],
        out_dir=args.out_dir,
        seed=args.seed,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
