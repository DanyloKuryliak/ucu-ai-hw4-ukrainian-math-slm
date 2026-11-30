"""Synthetic grade-5 problems for training (our own generator, not the source dataset's).

Each generator returns (statement, exact answer). Answers are computed with
Fraction and written in the canonical format. Usage:
  python synth.py --per_skill 150 --out synth.csv
"""
from __future__ import annotations

import argparse
import csv
import math
import random
from fractions import Fraction as F

from common import format_answer

R = random.Random()


def dec(x: F) -> str:
    """Decimal with a Ukrainian comma."""
    s = f"{float(x):.6f}".rstrip("0").rstrip(".")
    return s.replace(".", ",")


def rdec(lo: int, hi: int, places: int) -> F:
    return F(R.randint(lo * 10 ** places, hi * 10 ** places), 10 ** places)


def pick(*xs):
    return R.choice(xs)


def g_add_multi():
    d = R.randint(3, 6)
    a, b = R.randint(10 ** (d - 1), 10 ** d - 1), R.randint(10 ** (R.randint(2, d) - 1), 10 ** d - 1)
    return f"Обчисли: {a} + {b}", F(a + b)


def g_sub_multi():
    d = R.randint(3, 6)
    a = R.randint(10 ** (d - 1), 10 ** d - 1)
    b = R.randint(10, a)
    return f"Обчисли: {a} - {b}", F(a - b)


def g_mul_multi():
    a, b = R.randint(12, 9999), pick(R.randint(2, 9), R.randint(11, 99))
    return f"Обчисли: {a} × {b}", F(a * b)


def g_div_multi():
    b = pick(R.randint(2, 9), R.randint(11, 99))
    q = R.randint(11, 9999 // max(1, b // 3))
    return f"Обчисли: {b * q} : {b}", F(q)


def g_divrem():
    b, a = R.randint(2, 30), R.randint(20, 999)
    if R.random() < 0.5:
        return f"Знайди остачу від ділення {a} на {b}.", F(a % b)
    return f"Знайди неповну частку від ділення {a} на {b}.", F(a // b)


def g_divtest():
    d = pick(2, 3, 5, 9, 10)
    nums = [R.randint(100, 999) for _ in range(8)]
    return (f"Скільки з чисел {', '.join(map(str, nums))} діляться на {d}?",
            F(sum(n % d == 0 for n in nums)))


def g_round():
    n = R.randint(1000, 999999)
    place, p = pick(("десятків", 10), ("сотень", 100), ("тисяч", 1000))
    return f"Округли число {n} до {place}.", F((n + p // 2) // p * p)


def g_order():
    a, b, c = R.randint(50, 999), R.randint(2, 30), R.randint(2, 30)
    if R.random() < 0.5 and a > b * c:
        return f"Обчисли: {a} - {b} × {c}", F(a - b * c)
    return f"Обчисли: {a} + {b} × {c}", F(a + b * c)


def g_power():
    e = pick(2, 2, 3, 3, 4)
    base = R.randint(2, {2: 25, 3: 12, 4: 6}[e])
    sup = {2: "²", 3: "³", 4: "⁴"}[e]
    v = base ** e
    k = R.randint(1, 99)
    op = pick("", "+", "-")
    if op == "+":
        return f"Обчисли: {base}{sup} + {k}", F(v + k)
    if op == "-" and v > k:
        return f"Обчисли: {base}{sup} - {k}", F(v - k)
    return f"Обчисли: {base}{sup}", F(v)


def g_gcd():
    g = R.randint(2, 40)
    a, b = g * R.randint(1, 12), g * R.randint(1, 12)
    return f"Знайди найбільший спільний дільник чисел {a} і {b}.", F(math.gcd(a, b))


def g_lcm():
    a, b = R.randint(2, 40), R.randint(2, 40)
    return f"Знайди найменше спільне кратне чисел {a} і {b}.", F(a * b // math.gcd(a, b))


def g_dadd():
    a, b = rdec(0, 99, R.randint(1, 3)), rdec(0, 99, R.randint(1, 3))
    return f"Обчисли: {dec(a)} + {dec(b)}", a + b


def g_dsub():
    a, b = rdec(1, 99, R.randint(1, 3)), rdec(0, 99, R.randint(1, 3))
    a, b = max(a, b), min(a, b)
    return f"Обчисли: {dec(a)} - {dec(b)}", a - b


def g_dmul10():
    p = pick(10, 100, 1000)
    x = rdec(0, 999, R.randint(1, 3)) if R.random() < 0.6 else F(R.randint(1, 999))
    xs = dec(x) if x.denominator != 1 else str(x.numerator)
    if R.random() < 0.5:
        return f"Обчисли: {xs} × {p}", x * p
    return f"Обчисли: {xs} : {p}", x / p


def g_eq_add():
    x, a = R.randint(1, 999), R.randint(1, 999)
    t = R.randint(0, 3)
    if t == 0:
        return f"Розв'яжи рівняння: x + {a} = {x + a}", F(x)
    if t == 1:
        return f"Розв'яжи рівняння: {a} + x = {x + a}", F(x)
    if t == 2:
        return f"Розв'яжи рівняння: x - {a} = {x}", F(x + a)
    return f"Розв'яжи рівняння: {x + a} - x = {a}", F(x)


def g_eq_mul():
    x, a = R.randint(2, 99), R.randint(2, 30)
    t = R.randint(0, 3)
    if t == 0:
        return f"Розв'яжи рівняння: x × {a} = {x * a}", F(x)
    if t == 1:
        return f"Розв'яжи рівняння: {a} × x = {x * a}", F(x)
    if t == 2:
        return f"Розв'яжи рівняння: x : {a} = {x}", F(x * a)
    return f"Розв'яжи рівняння: {x * a} : x = {a}", F(x)


def g_reduce():
    g = R.randint(2, 30)
    a, b = R.randint(1, 15), R.randint(2, 20)
    while math.gcd(a, b) != 1 or a == b:
        a, b = R.randint(1, 15), R.randint(2, 20)
    n, d = a * g, b * g
    t = R.randint(0, 2)
    if t == 0:
        return f"Скороти дріб {n}/{d} повністю. Який чисельник має скорочений дріб?", F(a)
    if t == 1:
        return f"Скороти дріб {n}/{d} повністю. Який знаменник має скорочений дріб?", F(b)
    return f"На яке найбільше число можна скоротити дріб {n}/{d}?", F(g)


def g_mixed():
    d = R.randint(2, 12)
    n = R.randint(d + 1, d * 12)
    while n % d == 0:
        n += 1
    if R.random() < 0.5:
        return f"Виділи цілу частину неправильного дробу {n}/{d}.", F(n // d)
    return f"Запиши неправильний дріб {n}/{d} мішаним числом. Яка в нього дробова частина?", F(n % d, d)


def g_area():
    s, u = R.randint(2, 40), pick("мм", "см", "дм", "м", "км")
    obj = pick("квадрата", "квадратного аркуша", "квадратної ділянки")
    if R.random() < 0.5:
        return f"Площа {obj} дорівнює {s * s} {u}². Знайди довжину сторони.", F(s)
    a, b = R.randint(2, 40), R.randint(2, 40)
    return f"Довжина прямокутника {a} {u}, а ширина {b} {u}. Знайди його площу в {u}².", F(a * b)


def g_perim():
    s, u = R.randint(2, 99), pick("мм", "см", "дм", "м", "км")
    obj = pick("квадрата", "квадратної ділянки")
    if R.random() < 0.5:
        return f"Периметр {obj} дорівнює {4 * s} {u}. Знайди довжину сторони.", F(s)
    a, b = R.randint(2, 99), R.randint(2, 99)
    return f"Довжина прямокутника {a} {u}, а ширина {b} {u}. Знайди його периметр у {u}.", F(2 * (a + b))


def g_vol():
    u = pick("см", "дм", "м")
    t = R.randint(0, 2)
    if t == 0:
        s, h = R.randint(2, 60), R.randint(2, 20)
        return (f"Об'єм прямокутного паралелепіпеда дорівнює {s * h} {u}³, площа його основи {s} {u}². "
                f"Знайди висоту.", F(h))
    if t == 1:
        a = R.randint(2, 15)
        return f"Знайди об'єм куба з ребром {a} {u}.", F(a ** 3)
    a, b, c = R.randint(2, 20), R.randint(2, 20), R.randint(2, 20)
    obj = pick("Ящик", "Акваріум", "Коробка")
    return (f"{obj} має форму прямокутного паралелепіпеда з довжиною {a} {u}, шириною {b} {u} "
            f"і висотою {c} {u}. Знайди його об'єм.", F(a * b * c))


def g_time():
    t = R.randint(0, 5)
    if t == 0:
        h, m = R.randint(1, 23), R.randint(1, 59)
        return f"Запиши в хвилинах: {h} год {m} хв.", F(h * 60 + m)
    if t == 1:
        h = R.randint(1, 48)
        return f"Переведи {h} год у хвилини.", F(h * 60)
    if t == 2:
        m = R.randint(1, 120)
        return f"Переведи {m} хв у секунди.", F(m * 60)
    if t == 3:
        m = R.randint(1, 120)
        return f"Переведи {m * 60} с у хвилини.", F(m)
    if t == 4:
        m, s = R.randint(1, 59), R.randint(1, 59)
        return f"Запиши в секундах: {m} хв {s} с.", F(m * 60 + s)
    h = R.randint(1, 24)
    return f"Переведи {h * 60} хв у години.", F(h)


_LEN = {"мм": 1, "см": 10, "дм": 100, "м": 1000, "км": 1000000}
_LEN_ACC = {"мм": "міліметри", "см": "сантиметри", "дм": "дециметри", "м": "метри", "км": "кілометри"}
_LEN_LOC = {"мм": "міліметрах", "см": "сантиметрах", "дм": "дециметрах", "м": "метрах", "км": "кілометрах"}


def g_len():
    a, b = R.sample(list(_LEN), 2)
    ratio = F(_LEN[a], _LEN[b])
    if R.random() < 0.3 and _LEN[a] > _LEN[b]:
        x, y = R.randint(1, 50), R.randint(1, int(ratio) - 1) if ratio > 1 else 0
        return f"Запиши в {_LEN_LOC[b]}: {x} {a} {y} {b}.", x * ratio + y
    x = R.randint(1, 999)
    if ratio < 1:
        x = x * ratio.denominator
    return f"Переведи {x} {a} у {_LEN_ACC[b]}.", x * ratio


_MASS = {"г": 1, "кг": 1000, "ц": 100000, "т": 1000000}
_MASS_ACC = {"г": "грами", "кг": "кілограми", "ц": "центнери", "т": "тонни"}
_MASS_LOC = {"г": "грамах", "кг": "кілограмах", "ц": "центнерах", "т": "тоннах"}


def g_mass():
    a, b = R.sample(list(_MASS), 2)
    ratio = F(_MASS[a], _MASS[b])
    if R.random() < 0.3 and ratio > 1:
        x, y = R.randint(1, 50), R.randint(1, int(ratio) - 1)
        return f"Запиши в {_MASS_LOC[b]}: {x} {a} {y} {b}.", x * ratio + y
    x = R.randint(1, 99)
    if ratio < 1:
        x = x * ratio.denominator
    return f"Переведи {x} {a} у {_MASS_ACC[b]}.", x * ratio


def g_avg():
    k = R.randint(3, 5)
    mean = R.randint(5, 90)
    nums = [mean + R.randint(-10, 10) for _ in range(k - 1)]
    nums.append(mean * k - sum(nums))
    if nums[-1] <= 0:
        return g_avg()
    t = R.randint(0, 2)
    if t == 0:
        return f"Знайди середнє арифметичне чисел {', '.join(map(str, nums[:-1]))} і {nums[-1]}.", F(mean)
    if t == 1:
        return (f"Протягом кількох днів вимірювали довжину тіні дерева: {', '.join(f'{n} см' for n in nums)}. "
                f"Знайди середню довжину тіні в сантиметрах.", F(mean))
    return (f"Температура повітря протягом кількох днів: {', '.join(f'{n} °C' for n in nums)}. "
            f"Знайди середню температуру в градусах Цельсія.", F(mean))


def g_pct():
    p = pick(5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 80)
    base = R.randint(1, 60) * (100 // math.gcd(100, p))
    part = base * p // 100
    t = R.randint(0, 5)
    if t == 0:
        return f"Знайди {p}% від числа {base}.", F(part)
    if t == 1:
        return f"Знайди число, якщо його {p}% становлять {part}.", F(base)
    if t == 2:
        return f"Ціна товару {base} грн. Знижка становить {p}% від ціни. Скільки гривень становить знижка?", F(part)
    if t == 3:
        return f"Знижка становить {p}% від ціни, і це {part} грн. Скільки гривень коштував товар без знижки?", F(base)
    if t == 4:
        return (f"Довжина маршруту {base} км. Туристи вже пройшли {p}% маршруту. "
                f"Скільки кілометрів вони пройшли?", F(part))
    return f"Туристи пройшли {p}% маршруту, і це {part} км. Яка довжина всього маршруту в кілометрах?", F(base)


def g_motion():
    v, t = R.randint(3, 120), R.randint(2, 9)
    who = pick(("Катер пливе", "Катер"), ("Електричка рухається", "Електричка"), ("Велосипедист їде", "Велосипедист"),
               ("Літак летить", "Літак"), ("Автобус їде", "Автобус"))[0]
    k = R.randint(0, 4)
    if k == 0:
        return f"{who} рівномірно й долає {v * t} км за {t} год. Знайди швидкість руху в км/год.", F(v)
    if k == 1:
        return f"{who} зі сталою швидкістю {v} км/год. Яку відстань подолано за {t} год? Відповідь дай у км.", F(v * t)
    if k == 2:
        return (f"{who} зі сталою швидкістю {v} км/год. Весь шлях становить {v * t} км. "
                f"Скільки годин триває рух?", F(t))
    v2 = R.randint(3, 120)
    obj = pick("два автобуси", "два катери", "два велосипедисти", "дві машини")
    verb = pick("виїхали", "вирушили")
    if k == 3:
        return (f"Назустріч одне одному одночасно {verb} {obj}. Швидкість першого {v} км/год, швидкість другого "
                f"{v2} км/год. Вони зустрілися через {t} год. Яка була початкова відстань між ними, у км?",
                F((v + v2) * t))
    return (f"Назустріч одне одному одночасно {verb} {obj}. Початкова відстань між ними {(v + v2) * t} км, "
            f"швидкість першого {v} км/год, швидкість другого {v2} км/год. Через скільки годин вони зустрінуться?",
            F(t))


def g_word1():
    a, b = R.randint(2, 99), R.randint(2, 30)
    t = R.randint(0, 5)
    if t == 0:
        return f"Один зошит коштує {a} грн. Скільки гривень треба заплатити за {b} зошитів?", F(a * b)
    if t == 1:
        return f"Заплатили {a * b} грн за {b} зошитів, усі зошити однакові. Скільки гривень коштує один зошит?", F(a)
    if t == 2:
        return f"У кожному кошику є {a} груш. Усього є {b} кошиків. Скільки груш у всіх кошиках разом?", F(a * b)
    if t == 3:
        c = R.randint(1, a)
        return (f"Довжина першої стежки {a + c} м, а довжина другої стежки {a} м. "
                f"На скільки метрів перша стежка довша?", F(c))
    if t == 4:
        return f"У залі порівну розставили {a * b} стільців у {b} рядів. Скільки стільців у кожному ряду?", F(a)
    return f"Туристична група щодня проходить {a} км. Скільки кілометрів вона пройде за {b} днів?", F(a * b)


def g_word2():
    t = R.randint(0, 4)
    if t == 0:
        b, c = R.randint(10, 300), R.randint(10, 300)
        a = b + c + R.randint(1, 500)
        return (f"Довжина стрічки {a} см. Спершу відрізали {b} см, а потім ще {c} см. "
                f"Скільки сантиметрів стрічки лишилося?", F(a - b - c))
    if t == 1:
        a, b = R.randint(10, 300), R.randint(10, 300)
        c = R.randint(1, a + b)
        return (f"У мішку було {a} кг борошна. Додали ще {b} кг, а потім використали {c} кг. "
                f"Скільки кілограмів борошна лишилося?", F(a + b - c))
    if t == 2:
        k = R.randint(2, 12)
        tot = k * R.randint(5, 60)
        a = R.randint(1, tot - 1)
        return (f"Першого дня зібрали {a} кг яблук, другого дня зібрали {tot - a} кг. Усі яблука порівну "
                f"розклали у {k} ящиків. Скільки кілограмів яблук у кожному ящику?", F(tot // k))
    if t == 3:
        a, b, c = R.randint(2, 30), R.randint(2, 12), R.randint(1, 20)
        return (f"У їдальні є {a} столів. Біля кожного столу є {b} стільців, а ще є {c} стільців окремо "
                f"біля стіни. Скільки всього стільців у їдальні?", F(a * b + c))
    a, p, b, q = R.randint(2, 30), R.randint(10, 200), R.randint(2, 30), R.randint(10, 200)
    return (f"Продали {a} квитків для дітей по {p} грн і {b} квитків для дорослих по {q} грн. "
            f"Скільки гривень виручили?", F(a * p + b * q))


GENERATORS = {
    "N-ADD-MULTI": (g_add_multi, "Додавання багатоцифрових чисел стовпчиком"),
    "N-SUB-MULTI": (g_sub_multi, "Віднімання багатоцифрових чисел стовпчиком"),
    "N-MUL-MULTI": (g_mul_multi, "Множення багатоцифрового числа на одноцифрове й двоцифрове"),
    "N-DIV-MULTI": (g_div_multi, "Ділення багатоцифрового числа на число"),
    "N-DIVREM": (g_divrem, "Ділення з остачею"),
    "N-DIVTEST": (g_divtest, "Ознаки подільності"),
    "N-ROUND": (g_round, "Округлення натуральних чисел"),
    "N-ORDER": (g_order, "Порядок дій у виразах з додаванням і множенням"),
    "N-POWER": (g_power, "Степінь числа"),
    "N-GCD": (g_gcd, "Найбільший спільний дільник"),
    "N-LCM": (g_lcm, "Найменше спільне кратне"),
    "D-ADD": (g_dadd, "Додавання десяткових дробів"),
    "D-SUB": (g_dsub, "Віднімання десяткових дробів"),
    "D-MUL10": (g_dmul10, "Множення й ділення десяткових на 10, 100, 1000"),
    "EQ-ADD-SUB": (g_eq_add, "Рівняння: додавання й віднімання"),
    "EQ-MUL": (g_eq_mul, "Рівняння: множення й ділення"),
    "F-REDUCE": (g_reduce, "Скорочення дробів"),
    "F-MIXED": (g_mixed, "Неправильний дріб і мішане число"),
    "G-AREA": (g_area, "Площа прямокутника й квадрата"),
    "G-PERIM": (g_perim, "Периметр прямокутника й квадрата"),
    "G-VOL": (g_vol, "Об'єм прямокутного паралелепіпеда"),
    "U-TIME": (g_time, "Одиниці часу: секунда, хвилина, година, доба"),
    "U-LEN": (g_len, "Одиниці довжини: від міліметра до кілометра"),
    "U-MASS": (g_mass, "Одиниці маси: грам, кілограм, центнер, тонна"),
    "AVG": (g_avg, "Середнє арифметичне"),
    "P-PCT": (g_pct, "Відсотки"),
    "MOTION": (g_motion, "Задачі на рух"),
    "WORD-1": (g_word1, "Текстові задачі в одну дію"),
    "WORD-2": (g_word2, "Текстові задачі у дві дії"),
}


def generate(per_skill: int, seed: int = 0) -> list[dict]:
    R.seed(seed)
    rows, seen = [], set()
    for skill, (fn, title) in GENERATORS.items():
        n = 0
        while n < per_skill:
            st, ans = fn()
            if st in seen:
                continue
            seen.add(st)
            rows.append({"id": f"syn{len(rows):05d}", "skill": skill, "skill_title": title,
                         "statement": st, "answer": format_answer(F(ans), st)})
            n += 1
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_skill", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="synth.csv")
    a = ap.parse_args()
    rows = generate(a.per_skill, a.seed)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows to {a.out}")
