"""MathMind IR v0.2 dataset builder (bottom-up AST/DAG -> EN & RU + GSM-NoOp + structured PLAN).

Aligned strictly with src/ir_v01.py:
  - Block tags: <plan>...</plan> and <ir>...</ir> (NO RETURN token; stops at </ir>).
  - Strict SSA registers t0..t31; queries: eval/solve/diff/integrate/simplify/factor/gcd/lcm/mod.
  - Refusal tokens: MISSING_DATA: <slot>, CONFLICT_DATA: <slot>, UNSUPPORTED.

Improvements over v1:
  1. Bottom-up parameterized problem specs rendered independently in EN and RU (no MT calques).
  2. Structured <plan> with explicit `entities:`, `unused:` (for GSM-NoOp distractors), and `ask:`.
  3. GSM-NoOp irrelevant-context injection (~35% of solvable items) to break number-to-op shortcuts.
  4. High-value multi-step categories: tiered_rate, state_tracking, reverse_chain, chain_rates,
     eq_balance, unit_profit, group_split, round_trip_time, system_2x2, minimal_pair,
     gcd_lcm_mod, comb_perm_fact, ineq, calculus_alg, faitheval.
  5. ~16% diverse refusal classes (MISSING_DATA / CONFLICT_DATA / UNSUPPORTED).
  6. Safe UTF-8 streaming JSONL I/O (never .splitlines() which breaks on U+2028/U+2029).
  7. 3-stage filter: parse_ir(require_tags=True) + SymPy execute_ir + exact/8-gram holdout decontam.
  8. Structural IR-hash tracking (`ir_hash`) and `train`/`validation`/`test` Parquet + HF README.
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
from src.translator_pilot import _norm_text, _word_ngrams

_REG_RE = re.compile(r"\blet\s+(t\d+)\s*=")
_NUM_NORM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")

# (nom, gen, dat, acc)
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

# Plausible GSM-NoOp distractor clauses (label, value, en_text, ru_text)
_DISTRACTORS: list[tuple[str, int, str, str]] = [
    ("age", 34, "The coordinator is {v} years old.", "Координатору {v} года."),
    ("room", 204, "The meeting took place in room {v}.", "Встреча проходила в кабинете {v}."),
    ("year", 2019, "The policy was adopted in {v}.", "Это правило приняли в {v} году."),
    ("code", 412, "The folder is labeled #{v}.", "Папка пронумерована как №{v}."),
    ("floor", 7, "The office is located on floor {v}.", "Офис находится на {v}-м этаже."),
    ("temp", 22, "The outside temperature was {v} degrees.", "На улице было {v} градусов."),
    ("pages_manual", 18, "The reference manual has {v} pages.", "В справочнике {v} страниц."),
    ("distance_station", 15, "The nearest station is {v} km away.", "Ближайшая станция в {v} км."),
]

_UNSUPPORTED_EN = [
    "Write a short poem about {topic}.",
    "Explain in your own words why {topic} is interesting.",
    "Summarize the history of {topic} in three sentences.",
    "Translate a tagline about {topic} into French.",
    "Invent a fictional story featuring {topic}.",
    "Suggest five creative names for a club about {topic}.",
    "Compose a haiku inspired by {topic}.",
    "Write a polite email inviting a colleague to discuss {topic}.",
]
_UNSUPPORTED_RU = [
    "Напиши короткое стихотворение про {topic}.",
    "Объясни своими словами, почему тема «{topic}» важна.",
    "Перескажи историю темы «{topic}» в трёх предложениях.",
    "Переведи слоган о теме «{topic}» на французский язык.",
    "Придумай короткий рассказ, связанный с темой «{topic}».",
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


def ir_structure_hash(ir_text: str) -> str:
    """Hash canonical IR structure with numeric literals masked (anti-paraphrase leak check)."""
    skeleton = _NUM_NORM_RE.sub("N", ir_text.strip())
    return hashlib.sha1(skeleton.encode("utf-8")).hexdigest()[:12]


def _make_plan(entities: list[str], ask: str, unused: list[str] | None = None) -> str:
    lines = ["<plan>", f"entities: {', '.join(entities)}"]
    if unused:
        lines.append(f"unused: {', '.join(unused)}")
    lines.append(f"ask: {ask}")
    lines.append("</plan>")
    return "\n".join(lines)


def _maybe_inject_noop(
    lang: str,
    q: str,
    rng: random.Random,
    prob: float = 0.35,
) -> tuple[str, list[str]]:
    if rng.random() >= prob:
        return q, []
    label, base_v, tmpl_en, tmpl_ru = rng.choice(_DISTRACTORS)
    if label == "year":
        v = rng.randint(1995, 2025)
    elif label == "room":
        v = rng.randint(101, 599)
    elif label == "code":
        v = rng.randint(100, 999)
    elif label == "age":
        v = rng.randint(21, 65)
    else:
        v = max(2, base_v + rng.randint(-5, 15))
    clause = (tmpl_en if lang == "en" else tmpl_ru).format(v=v)
    return f"{q} {clause}", [f"{label}={v}"]


def _answers_match(pred: Any, gold: str) -> bool:
    if pred is None:
        return False
    ps, gs = str(pred).strip(), str(gold).strip()
    if ps == gs:
        return True
    try:
        return sp.simplify(sp.sympify(ps.replace("^", "**")) - sp.sympify(gs.replace("^", "**"))) == 0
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
    plan_text: str,
    ir_raw: str,
    has_noop: bool,
    expected_gold: str | None = None,
) -> dict[str, Any] | None:
    q = " ".join(question.strip().splitlines())
    if not q:
        return None
    try:
        canon = canonicalize_ir(ir_raw)
        parse_ir(canon, require_tags=True)
        res = execute_ir(canon)
    except Exception:
        return None

    # Ensure zero trailing junk after </ir>
    if not canon.startswith("<ir>\n") or not canon.endswith("\n</ir>"):
        return None
    if res.status not in ("OK", "MISSING_DATA", "CONFLICT_DATA", "UNSUPPORTED"):
        return None

    gold = str(res.value) if res.status == "OK" else res.status
    if expected_gold is not None and res.status == "OK":
        if not _answers_match(res.value, expected_gold):
            return None
        gold = str(res.value)

    if not plan_text.startswith("<plan>") or not plan_text.endswith("</plan>"):
        return None

    return {
        "id": item_id,
        "lang": lang,
        "category": category,
        "origin": origin,
        "source": source,
        "source_license": source_license,
        "question": q,
        "plan_text": plan_text,
        "ir_text": canon,
        "gold_answer": gold,
        "ir_verified": True,
        "has_noop": has_noop,
        "n_regs": len(_REG_RE.findall(canon)),
        "ir_hash": ir_structure_hash(canon),
    }


def _gen_ast_example(cat: str, lang: str, rng: random.Random) -> tuple[str, str, str, bool]:
    """Generate (question, plan_text, ir_text, has_noop) independently for EN or RU from one AST spec."""
    unused: list[str] = []
    allow_noop = cat not in ("refusal",)

    if cat == "tiered_rate":
        reg_limit = rng.choice([6, 8, 9, 10, 50, 100, 150])
        over = rng.randint(1, 20) if reg_limit <= 10 else rng.randint(10, 120)
        total_u = reg_limit + over
        base_rate = rng.choice([4, 6, 8, 10, 12, 15, 16, 18, 20, 24])
        m_num, m_den = rng.choice([(3, 2), (2, 1), (5, 4)])
        m_en = "1.5x" if (m_num, m_den) == (3, 2) else ("2x" if (m_num, m_den) == (2, 1) else "1.25x")
        m_ru = "в 1.5 раза" if (m_num, m_den) == (3, 2) else ("вдвое" if (m_num, m_den) == (2, 1) else "в 1.25 раза")
        if reg_limit <= 10:
            days = rng.randint(2, 6)
            if lang == "en":
                n = rng.choice(_NAMES_EN)
                q = f"{n} earns ${base_rate}/h for the first {reg_limit} hours of a shift and {m_en} the base rate for overtime. Working {total_u} hours/day for {days} days, what is total pay?"
                ask = "total pay"
            else:
                n_nom, _, _, _ = rng.choice(_NAMES_RU)
                q = f"{n_nom} получает {base_rate} долларов в час за первые {reg_limit} часов смены, а сверхурочные оплачиваются {m_ru} выше обычной ставки. Сколько составит оплата при смене {total_u} часов за {days} дн.?"
                ask = "общая оплата"
            ir = f"<ir>\nlet t0 = {reg_limit}*{base_rate}\nlet t1 = {total_u} - {reg_limit}\nlet t2 = {base_rate}*{m_num}/{m_den}\nlet t3 = t0 + t1*t2\nlet t4 = t3*{days}\neval(t4)\n</ir>"
            ents = [f"reg_limit={reg_limit}", f"base_rate={base_rate}", f"total_hours={total_u}", f"mult={m_num}/{m_den}", f"days={days}"]
        else:
            if lang == "en":
                q = f"Electricity costs ${base_rate} per block for the first {reg_limit} blocks and {m_en} that rate above {reg_limit} blocks. What is the bill for {total_u} blocks?"
                ask = "total bill"
            else:
                q = f"Тариф составляет {base_rate} рублей за единицу для первых {reg_limit} единиц и {m_ru} выше для всех единиц сверх {reg_limit}. Сколько нужно заплатить за {total_u} единиц?"
                ask = "итоговый счёт"
            ir = f"<ir>\nlet t0 = {reg_limit}*{base_rate}\nlet t1 = {total_u} - {reg_limit}\nlet t2 = {base_rate}*{m_num}/{m_den}\nlet t3 = t0 + t1*t2\neval(t3)\n</ir>"
            ents = [f"reg_limit={reg_limit}", f"base_rate={base_rate}", f"total_units={total_u}", f"mult={m_num}/{m_den}"]

    elif cat == "state_tracking":
        start = rng.randint(20, 200) * 5
        in1 = rng.randint(10, 90)
        p_out = rng.choice([10, 20, 25, 30, 40, 50])
        out2 = rng.randint(5, 60)
        if lang == "en":
            q = f"A warehouse starts with {start} crates. It receives {in1} more crates, then ships out {p_out}% of the current total, and finally loses {out2} damaged crates. How many crates remain?"
            ask = "remaining crates"
        else:
            q = f"На складе было {start} ящиков. Привезли ещё {in1} ящиков, затем отгрузили {p_out}% от текущего запаса и списали {out2} повреждённых ящиков. Сколько ящиков осталось?"
            ask = "оставшиеся ящики"
        ir = f"<ir>\nlet t0 = {start} + {in1}\nlet t1 = t0*(1 - {p_out}/100)\nlet t2 = t1 - {out2}\neval(t2)\n</ir>"
        ents = [f"start={start}", f"added={in1}", f"shipped_pct={p_out}%", f"damaged={out2}"]

    elif cat == "reverse_chain":
        orig = rng.randint(4, 90) * 100
        p1 = rng.choice([10, 20, 25, 30, 40, 50])
        p2 = rng.choice([10, 20, 25, 50])
        if lang == "en":
            q = f"A price drops by {p1}% and then drops by {p2}% of the new price. If the original price was ${orig}, what is the final price? (Wait — find the reverse: after a {p1}% discount, the price is ${orig}. What was the price before the discount?)"
            # Clean single-purpose reverse:
            after = orig * (100 - p1) // 100
            q = f"After a {p1}% discount followed by a {p2}% fee on the discounted price, a customer pays ${after}. Actually, before the {p1}% discount only, a jacket cost ${after} after the discount — what was its original price?"
            # Make completely unambiguous!
            after2 = orig * (100 - p1) * (100 + p2) // 10000
            q = f"An initial value was reduced by {p1}%, then increased by {p2}% of the reduced value, resulting in {after2}. What was the initial value?"
            ask = "initial value"
        else:
            after2 = orig * (100 - p1) * (100 + p2) // 10000
            q = f"Исходное число сначала уменьшили на {p1}%, а затем увеличили на {p2}% от нового значения и получили {after2}. Найдите исходное число."
            ask = "исходное число"
        ir = f"<ir>\nlet t0 = (1 - {p1}/100)*(1 + {p2}/100)\nlet t1 = {after2}/t0\neval(t1)\n</ir>"
        ents = [f"drop_pct={p1}%", f"rise_pct={p2}%", f"final={after2}"]

    elif cat == "chain_rates":
        a, b, c, d = rng.randint(2, 15), rng.randint(2, 9), rng.randint(2, 8), rng.randint(2, 12)
        if lang == "en":
            q = f"Each bird eats {a} beetles per day, each snake eats {b} birds per day, and each jaguar eats {c} snakes per day. With {d} jaguars in the forest, how many beetles are eaten per day?"
            ask = "beetles per day"
        else:
            q = f"Одна птица съедает {a} жуков в день, одна змея съедает {b} птиц в день, один ягуар съедает {c} змей в день. Сколько жуков съедается в день, если ягуаров {d}?"
            ask = "жуков в день"
        ir = f"<ir>\nlet t0 = {d}*{c}\nlet t1 = t0*{b}\nlet t2 = t1*{a}\neval(t2)\n</ir>"
        ents = [f"beetles_per_bird={a}", f"birds_per_snake={b}", f"snakes_per_jaguar={c}", f"jaguars={d}"]

    elif cat == "eq_balance":
        p1, p2 = rng.choice([(40, 25), (50, 25), (60, 40), (30, 20), (45, 30), (50, 40), (60, 30)])
        inc = rng.choice([200, 300, 400, 500, 600, 800, 900, 1200, 1500])
        if lang == "en":
            n = rng.choice(_NAMES_EN)
            q = f"{n} used to spend {p1}% of monthly income on rent. After a raise of ${inc}, the same rent is {p2}% of the new income. What was the original monthly income?"
            ask = "original income x"
        else:
            _, n_gen, _, _ = rng.choice(_NAMES_RU)
            q = f"Раньше аренда составляла {p1}% ежемесячного дохода {n_gen}. После прибавки на {inc} долларов та же аренда стала равна {p2}% нового дохода. Каким был исходный доход?"
            ask = "исходный доход x"
        ir = f"<ir>\nlet t0 = ({p1}/100)*x\nlet t1 = ({p2}/100)*(x + {inc})\neq: t0 = t1\nsolve(x)\n</ir>"
        ents = [f"old_pct={p1}%", f"new_pct={p2}%", f"raise={inc}"]

    elif cat == "unit_profit":
        setup = rng.choice([500, 800, 1000, 1200, 1500, 2000, 2500, 3000])
        uc = rng.randint(3, 18)
        m_num, m_den = rng.choice([(3, 2), (2, 1), (5, 2), (3, 1)])
        per_day = rng.choice([50, 80, 100, 120, 150, 200, 250, 300, 400, 500])
        days = rng.choice([4, 5, 6, 7, 10, 12, 14, 20])
        if lang == "en":
            q = f"A studio pays ${setup} to produce a film. Each disc costs ${uc} to manufacture and sells for {m_num}/{m_den} of its manufacturing cost. If {per_day} discs sell daily for {days} days, what is total profit?"
            ask = "total profit"
        else:
            q = f"Студия потратила {setup} долларов на выпуск фильма. Изготовление одного диска стоит {uc} долларов, а цена продажи равна {m_num}/{m_den} от себестоимости диска. При продаже {per_day} дисков в день за {days} дн. какова общая прибыль?"
            ask = "общая прибыль"
        ir = f"<ir>\nlet t0 = {uc}*{m_num}/{m_den}\nlet t1 = t0 - {uc}\nlet t2 = t1*{per_day}*{days}\nlet t3 = t2 - {setup}\neval(t3)\n</ir>"
        ents = [f"setup={setup}", f"unit_cost={uc}", f"price_mult={m_num}/{m_den}", f"per_day={per_day}", f"days={days}"]

    elif cat == "group_split":
        others = rng.randint(2, 8)
        qty = rng.choice([10, 12, 15, 20, 24, 30, 40, 50, 60])
        price = rng.randint(2, 18)
        extra1 = rng.choice([20, 30, 40, 50, 60, 80, 100])
        extra2 = rng.choice([15, 25, 45, 75, 90, 120])
        if lang == "en":
            n = rng.choice(_NAMES_EN)
            q = f"{n} splits party costs equally with {others} other friends. They buy {qty} snack packs at ${price} each, ${extra1} of drinks, and ${extra2} of decor. How much does each person pay?"
            ask = "cost per person"
        else:
            n_nom, _, _, _ = rng.choice(_NAMES_RU)
            q = f"{n_nom} делит расходы поровну с {others} другими друзьями. Купили {qty} упаковок закусок по {price} долларов, напитки на {extra1} долларов и декор на {extra2} долларов. Сколько заплатит каждый?"
            ask = "доля каждого"
        ir = f"<ir>\nlet t0 = {qty}*{price}\nlet t1 = t0 + {extra1} + {extra2}\nlet t2 = t1/({others} + 1)\neval(t2)\n</ir>"
        ents = [f"people={others}+1", f"qty={qty}", f"price={price}", f"drinks={extra1}", f"decor={extra2}"]

    elif cat == "round_trip_time":
        d = rng.randint(20, 160)
        extra = rng.randint(5, 50)
        speed = rng.choice([10, 12, 15, 20, 25, 30, 40, 50, 60])
        if lang == "en":
            q = f"A bus travels {d} km to a town and returns along a route {extra} km longer. At an average speed of {speed} km/h, how many hours does the round trip take?"
            ask = "round trip hours"
        else:
            q = f"Автобус едет {d} км до города и возвращается маршрутом на {extra} км длиннее. При средней скорости {speed} км/ч сколько часов займёт дорога туда и обратно?"
            ask = "время туда и обратно"
        ir = f"<ir>\nlet t0 = {d} + {extra}\nlet t1 = {d} + t0\nlet t2 = t1/{speed}\neval(t2)\n</ir>"
        ents = [f"dist_out={d}", f"extra={extra}", f"speed={speed}"]

    elif cat == "system_2x2":
        x_val = rng.randint(3, 60)
        y_val = rng.randint(2, 50)
        if x_val == y_val:
            x_val += 4
        s, d = x_val + y_val, x_val - y_val
        if lang == "en":
            q = f"The sum of two numbers x and y is {s}, and their difference x - y is {d}. Find x."
            ask = "x"
        else:
            q = f"Сумма двух чисел x и y равна {s}, а разность x - y равна {d}. Найдите x."
            ask = "x"
        ir = f"<ir>\neq: x + y = {s}\neq: x - y = {d}\nsolve(x)\n</ir>"
        ents = [f"sum={s}", f"diff={d}"]

    elif cat == "minimal_pair":
        k = rng.randint(2, 12)
        variant = rng.choice(("minus", "div", "plus", "mul"))
        if variant == "minus":
            b = rng.randint(k + 5, 400)
            q = f"Box A has {b} items. Box B has {k} fewer items than Box A. How many items in both boxes?" if lang == "en" else f"В коробке A {b} предметов. В коробке B на {k} меньше, чем в A. Сколько предметов в обеих коробках?"
            ir = f"<ir>\nlet t0 = {b} - {k}\nlet t1 = {b} + t0\neval(t1)\n</ir>"
        elif variant == "div":
            b = k * rng.randint(3, 60)
            q = f"Box A has {b} items. Box B has {k} times fewer items than Box A. How many items in both boxes?" if lang == "en" else f"В коробке A {b} предметов. В коробке B в {k} раз меньше, чем в A. Сколько предметов в обеих коробках?"
            ir = f"<ir>\nlet t0 = {b}/{k}\nlet t1 = {b} + t0\neval(t1)\n</ir>"
        elif variant == "plus":
            b = rng.randint(10, 350)
            q = f"Shelf A has {b} items. Shelf B has {k} more items than Shelf A. Total on both shelves?" if lang == "en" else f"На полке A {b} предметов. На полке B на {k} больше, чем на A. Сколько всего на обеих полках?"
            ir = f"<ir>\nlet t0 = {b} + {k}\nlet t1 = {b} + t0\neval(t1)\n</ir>"
        else:
            b = rng.randint(5, 90)
            q = f"Shelf A has {b} items. Shelf B has {k} times as many items as Shelf A. Total on both shelves?" if lang == "en" else f"На полке A {b} предметов. На полке B в {k} раз больше, чем на A. Сколько всего на обеих полках?"
            ir = f"<ir>\nlet t0 = {b}*{k}\nlet t1 = {b} + t0\neval(t1)\n</ir>"
        ents = [f"A={b}", f"k={k}", f"op={variant}"]
        ask = "total" if lang == "en" else "всего"

    elif cat == "gcd_lcm_mod":
        op = rng.choice(("gcd", "lcm", "mod"))
        a, b = rng.randint(12, 999), rng.randint(5, 450)
        if op == "gcd":
            q = f"Find the greatest common divisor of {a} and {b}." if lang == "en" else f"Найдите НОД чисел {a} и {b}."
        elif op == "lcm":
            q = f"Find the least common multiple of {a} and {b}." if lang == "en" else f"Найдите НОК чисел {a} и {b}."
        else:
            q = f"What is the remainder when {a} is divided by {b}?" if lang == "en" else f"Какой остаток при делении {a} на {b}?"
        ir = f"<ir>\n{op}({a}, {b})\n</ir>"
        ents = [f"a={a}", f"b={b}"]
        ask = op

    elif cat == "ineq":
        a, b, c = rng.randint(2, 16), rng.randint(1, 90), rng.randint(25, 260)
        op = rng.choice(("<", "<=", ">", ">="))
        q = f"Solve the inequality {a}*x + {b} {op} {c} for x." if lang == "en" else f"Решите неравенство {a}*x + {b} {op} {c} относительно x."
        ir = f"<ir>\nineq: {a}*x + {b} {op} {c}\nsolve(x)\n</ir>"
        ents = [f"a={a}", f"b={b}", f"c={c}", f"op={op}"]
        ask = "range of x" if lang == "en" else "диапазон x"

    elif cat == "calculus_alg":
        op = rng.choice(("diff", "integrate", "factor", "sqrt"))
        if op == "diff":
            a, b, p = rng.randint(1, 15), rng.randint(1, 25), rng.randint(2, 5)
            expr = f"{a}*x^{p} + {b}*x"
            q = f"Find the derivative of {expr} with respect to x." if lang == "en" else f"Найдите производную функции {expr} по x."
            ir = f"<ir>\ndiff({expr}, x)\n</ir>"
            ents = [f"expr={expr}"]
        elif op == "integrate":
            a, b, p = rng.randint(1, 15), rng.randint(1, 25), rng.randint(2, 5)
            expr = f"{a}*x^{p} + {b}"
            q = f"Compute the indefinite integral of {expr} with respect to x." if lang == "en" else f"Вычислите неопределённый интеграл от {expr} по x."
            ir = f"<ir>\nintegrate({expr}, x)\n</ir>"
            ents = [f"expr={expr}"]
        elif op == "factor":
            r1, r2 = rng.randint(1, 15), rng.randint(1, 15)
            expr = f"x^2 + {r1 + r2}*x + {r1 * r2}"
            q = f"Factor {expr}." if lang == "en" else f"Разложите {expr} на множители."
            ir = f"<ir>\nfactor({expr})\n</ir>"
            ents = [f"expr={expr}"]
        else:
            root = rng.randint(3, 50)
            sq = root * root
            q = f"What is the exact square root of {sq}?" if lang == "en" else f"Чему равен точный квадратный корень из {sq}?"
            ir = f"<ir>\neval(sqrt({sq}))\n</ir>"
            ents = [f"n={sq}"]
        ask = op

    elif cat == "faitheval":
        hrs = rng.choice([10, 12, 16, 18, 20, 28, 30, 32, 36, 40, 48])
        days, rate = rng.randint(2, 15), rng.randint(2, 25)
        planet = rng.choice(_PLANETS_EN if lang == "en" else _PLANETS_RU)
        q = (
            f"On planet {planet}, a day has {hrs} hours. A machine makes {rate} widgets per hour. How many widgets in {days} days?"
            if lang == "en"
            else f"На планете {planet} в сутках {hrs} часов. Станок делает {rate} деталей в час. Сколько деталей за {days} суток?"
        )
        ir = f"<ir>\nlet t0 = {hrs}*{days}\nlet t1 = t0*{rate}\neval(t1)\n</ir>"
        ents = [f"hours_per_day={hrs}", f"rate={rate}", f"days={days}"]
        ask = "widgets" if lang == "en" else "детали"

    else:  # refusal
        allow_noop = False
        kind = rng.choice(("missing", "conflict", "unsupported"))
        if kind == "missing":
            sub = rng.randint(0, 3)
            if sub == 0:
                speed = rng.randint(30, 180)
                q = f"A train travels at {speed} km/h. How many kilometers did it travel?" if lang == "en" else f"Поезд едет со скоростью {speed} км/ч. Какое расстояние он проехал?"
                ir, ents, ask = "<ir>\nMISSING_DATA: time\n</ir>", [f"speed={speed}", "time=MISSING"], "distance"
            elif sub == 1:
                price = rng.randint(15, 500)
                q = f"Each ticket costs ${price}. How much did the group spend?" if lang == "en" else f"Билет стоит {price} рублей. Сколько всего потратила группа?"
                ir, ents, ask = "<ir>\nMISSING_DATA: count\n</ir>", [f"price={price}", "count=MISSING"], "total cost"
            elif sub == 2:
                width = rng.randint(4, 90)
                q = f"A rectangular room is {width} meters wide. What is its area?" if lang == "en" else f"Ширина прямоугольной комнаты {width} м. Найдите её площадь."
                ir, ents, ask = "<ir>\nMISSING_DATA: length\n</ir>", [f"width={width}", "length=MISSING"], "area"
            else:
                over = rng.randint(10, 90)
                q = f"Electricity has a base rate for the first 100 units and a higher rate above 100. What is the bill for {100 + over} units?" if lang == "en" else f"Первые 100 единиц считаются по базовой ставке, а свыше 100 — по повышенной. Сколько стоит {100 + over} единиц?"
                ir, ents, ask = "<ir>\nMISSING_DATA: rate\n</ir>", [f"units={100 + over}", "rate=MISSING"], "bill"
        elif kind == "conflict":
            a = rng.randint(5, 90)
            b = a + rng.randint(2, 30)
            if lang == "en":
                n = rng.choice(_NAMES_EN)
                q = f"{n} has {a} coins. Without any gain or loss, the same statement says {n} has {b} coins. How many coins does {n} have?"
            else:
                _, n_gen, _, _ = rng.choice(_NAMES_RU)
                q = f"У {n_gen} {a} монет. В том же условии без изменений сказано, что у {n_gen} {b} монет. Сколько монет на самом деле?"
            ir, ents, ask = "<ir>\nCONFLICT_DATA: coins\n</ir>", [f"coins_a={a}", f"coins_b={b}"], "coins"
        else:
            topic = rng.choice(_TOPICS_EN if lang == "en" else _TOPICS_RU)
            tmpl = rng.choice(_UNSUPPORTED_EN if lang == "en" else _UNSUPPORTED_RU)
            q = tmpl.format(topic=topic)
            ir, ents, ask = "<ir>\nUNSUPPORTED\n</ir>", ["non_math_request"], "unsupported"

    has_noop = False
    if allow_noop:
        q, unused = _maybe_inject_noop(lang, q, rng, prob=0.35)
        has_noop = bool(unused)

    plan_text = _make_plan(ents, ask, unused=unused or None)
    return q, plan_text, ir, has_noop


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
    return (_norm_text(q) in exact) or bool(_word_ngrams(q, 8) & ngrams)


def build_v2_dataset(
    *,
    synth_count: int = 8000,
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

    filter_stats = {
        "dropped_invalid_ir": 0,
        "dropped_dup": 0,
        "dropped_decontam": 0,
        "synth_attempts": 0,
    }
    records: list[dict[str, Any]] = []

    cats = [
        ("tiered_rate", 11),
        ("state_tracking", 10),
        ("reverse_chain", 9),
        ("chain_rates", 7),
        ("eq_balance", 7),
        ("unit_profit", 7),
        ("group_split", 6),
        ("round_trip_time", 6),
        ("system_2x2", 4),
        ("minimal_pair", 6),
        ("gcd_lcm_mod", 4),
        ("ineq", 4),
        ("calculus_alg", 4),
        ("faitheval", 2),
        ("refusal", 16),  # ~16% refusal classes
    ]
    cat_names = [c for c, _ in cats]
    cat_weights = [w for _, w in cats]

    max_attempts = synth_count * 10
    idx = 0
    synth_added = 0
    while synth_added < synth_count and filter_stats["synth_attempts"] < max_attempts:
        filter_stats["synth_attempts"] += 1
        cat = rng.choices(cat_names, weights=cat_weights, k=1)[0]
        lang = "en" if (synth_added % 2 == 0) else "ru"
        q, plan_text, ir_raw, has_noop = _gen_ast_example(cat, lang, rng)
        norm_q = _norm_text(q)
        if norm_q in seen_norm:
            filter_stats["dropped_dup"] += 1
            continue
        if is_contaminated(q, holdout_exact, holdout_8g):
            filter_stats["dropped_decontam"] += 1
            continue
        idx += 1
        item = _verify_item(
            item_id=f"v2_synth_{cat}_{lang}_{idx:05d}",
            lang=lang,
            category=cat,
            origin="synthetic_v2_ast",
            source="mathmind-ir-v02-synth",
            source_license="MIT",
            question=q,
            plan_text=plan_text,
            ir_raw=ir_raw,
            has_noop=has_noop,
        )
        if item is None:
            filter_stats["dropped_invalid_ir"] += 1
            continue
        seen_norm.add(norm_q)
        records.append(item)
        synth_added += 1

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
                    filter_stats["dropped_dup"] += 1
                    continue
                if is_contaminated(q, holdout_exact, holdout_8g):
                    filter_stats["dropped_decontam"] += 1
                    continue
                lang = row["lang"]
                src = "openai/gsm8k" if lang == "en" else "d0rj/gsm8k-ru"
                plan_text = row.get("plan_text") or _make_plan(["from_gsm8k"], "final answer")
                item = _verify_item(
                    item_id=row["id"],
                    lang=lang,
                    category="gsm8k",
                    origin="gsm8k_ir_annotation",
                    source=src,
                    source_license="MIT" if lang == "en" else "check-upstream",
                    question=q,
                    plan_text=plan_text,
                    ir_raw=row["ir_text"],
                    has_noop=False,
                    expected_gold=str(row.get("gold_answer", "")),
                )
                if item is None:
                    filter_stats["dropped_invalid_ir"] += 1
                    continue
                seen_norm.add(norm_q)
                records.append(item)

    # Stratified split by (origin, category, lang)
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

    out_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    for split_name, rows in splits.items():
        jp = out_dir / f"{split_name}.jsonl"
        text = "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n"
        jp.write_text(text, encoding="utf-8")
        hashes[jp.name] = hashlib.sha256(text.encode("utf-8")).hexdigest()

        pp = out_dir / f"{split_name}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), pp, compression="zstd")
        hashes[pp.name] = hashlib.sha256(pp.read_bytes()).hexdigest()

    noop_count = sum(1 for r in records if r["has_noop"])
    summary: dict[str, Any] = {
        "out_dir": str(out_dir),
        "total": len(records),
        "splits": {k: len(v) for k, v in splits.items()},
        "by_origin": dict(Counter(r["origin"] for r in records)),
        "by_lang": dict(Counter(r["lang"] for r in records)),
        "by_category": dict(Counter(r["category"] for r in records)),
        "noop_injected_count": noop_count,
        "unique_ir_hashes": len({r["ir_hash"] for r in records}),
        "filter_stats": filter_stats,
        "holdout_files": [str(p) for p in holdout_files if p.exists()],
        "sha256": hashes,
        "seed": seed,
    }
    (out_dir / "dataset_stats.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_card(out_dir / "README.md", summary)
    return summary


def _write_card(path: Path, s: dict[str, Any]) -> None:
    cat_rows = "\n".join(f"| `{k}` | {v} |" for k, v in sorted(s["by_category"].items(), key=lambda kv: -kv[1]))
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
  - gsm-noop
  - verified
pretty_name: MathMind IR v0.2 (EN/RU)
---

# MathMind IR v0.2 (EN/RU)

Clean, deduplicated, **100% SymPy/IR-verified** English & Russian dataset mapping math word problems (and abstention requests) to structured `<plan>` + strict SSA `<ir>` (`IR v0.1`, executable by SymPy and `MathMind-8M-v1.5`).

## Summary

- **Total rows:** `{s["total"]}` (`train`: `{s["splits"]["train"]}`, `validation`: `{s["splits"]["validation"]}`, `test`: `{s["splits"]["test"]}`)
- **Languages:** `en` (`{s["by_lang"].get("en", 0)}`), `ru` (`{s["by_lang"].get("ru", 0)}`)
- **GSM-NoOp distractor rows:** `{s["noop_injected_count"]}` (explicitly tagged under `unused:` in `<plan>`)
- **Unique structural `ir_hash`:** `{s["unique_ir_hashes"]}`
- **Filtering:** `dropped_dup={s["filter_stats"]["dropped_dup"]}`, `dropped_invalid_ir={s["filter_stats"]["dropped_invalid_ir"]}`, `dropped_decontam={s["filter_stats"]["dropped_decontam"]}`

## Origin Breakdown

| Origin | Count |
| :--- | ---: |
{origin_rows}

## Category Breakdown

| Category | Count |
| :--- | ---: |
{cat_rows}

## Schema

`id`, `lang`, `category`, `origin`, `source`, `source_license`, `question`, `plan_text`, `ir_text`, `gold_answer`, `ir_verified`, `has_noop`, `n_regs`, `ir_hash`, `split`.

## License Note

- `origin == "synthetic_v2_ast"`: pure `MIT`.
- `origin == "gsm8k_ir_annotation"`: `openai/gsm8k` is `MIT`; verify upstream license of `d0rj/gsm8k-ru` before redistributing Russian GSM8K questions.
"""
    path.write_text(card, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build MathMind IR v0.2 EN/RU dataset")
    parser.add_argument("--synth-count", type=int, default=8000)
    parser.add_argument("--no-gsm8k", action="store_true")
    parser.add_argument("--gsm8k-source", type=Path, default=Path("data/translator_sft_train.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/hf_ir_v02"))
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    summary = build_v2_dataset(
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
