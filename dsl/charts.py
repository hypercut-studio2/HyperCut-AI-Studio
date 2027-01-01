"""CHART: graphs that draw themselves, with numbers that count along.

A chart is an ordinary scene, so everything in it can be changed later with SCENE set. The layout follows the
canvas: a wide one gets a wide chart, an upright one a tall one with larger letters. One colour carries the data.
HIGHLIGHT lets one value stand out and turns the others grey, which says more than a colour for each."""

import csv, io, json, math

from engine.model import safe, seconds
from .parser import number, options
from .schema import EditError, closest

KINDS = dict(
    column="Upright bars that grow from the ground",
    bar="Lying bars, good for long names",
    line="A line that is drawn from left to right",
    area="A line with a filled ground",
    pie="Shares of a whole",
    donut="Shares of a whole with a number in the middle",
    number="One large number that counts up",
    progress="A ring that fills up to a share",
    race="Bars that overtake each other over time",
)
FORM = 'CHART add column|bar|line|area|pie|donut|number|progress|race \'{"Mon":3,"Tue":5}\'|FILE.csv ON T1 AT 0 DUR 4 AS chart1 [TITLE "..."] [UNIT "%"] [COLOR C] [HIGHLIGHT NAME] [BACK C|none] [INK C] [DECIMALS N] [GROW T] [FONT NAME]'
SHARES = ["#36c5b0", "#ff9f5a", "#6cb6ff", "#ffd166", "#c79bff", "#ff8cc6", "#9bd770", "#8fa3b5"]


def read(text, root):
    """[(name, value)], or for a race [(name, [values])] with the names of the moments."""
    if text.lower().endswith(".csv") and not text.lstrip().startswith(("{", "[")):
        path = safe(root / "assets", text.removeprefix("assets/"))
        if not path.is_file():
            raise EditError(f"There is no file '{text}' in assets/", "missing_file")
        raw = path.read_text(encoding="utf-8-sig")
        rows = [r for r in csv.reader(io.StringIO(raw), delimiter=";" if raw.count(";") > raw.count(",") else ",") if any(x.strip() for x in r)]
        comma = raw.count(";") > raw.count(",")  # Such files write 3,5 and not 3.5

        def value(x):
            x = x.strip().replace(" ", "").replace("%", "")
            return float(x.replace(",", ".") if comma else x)

        try:
            value(rows[0][1])
            head = None
        except (ValueError, IndexError):
            head = [x.strip() for x in rows[0]]
        if rows and len(rows[0]) > 2:  # The first line names the moments, and those can be numbers too
            head = [x.strip() for x in rows[0]]
        rows = rows[1:] if head else rows
        try:
            if head and len(head) > 2:
                return [(r[0].strip(), [value(x) for x in r[1 : len(head)]]) for r in rows], head[1:]
            return [(r[0].strip(), value(r[1])) for r in rows], None
        except (ValueError, IndexError):
            raise EditError(f"'{text}' needs a name and a number in every row", "syntax") from None
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise EditError(f"The numbers were not understood: {exc}", "syntax", FORM) from None
    if isinstance(data, (int, float)):
        return [("", float(data))], None
    if isinstance(data, dict) and data and all(isinstance(v, dict) for v in data.values()):
        moments = list(data)
        names = list(dict.fromkeys(n for v in data.values() for n in v))
        return [(n, [float(data[m].get(n, 0)) for m in moments]) for n in names], moments
    rows = list(data.items()) if isinstance(data, dict) else data
    try:
        return [(str(a), float(b)) for a, b in rows], None
    except (TypeError, ValueError):
        raise EditError("Give names with numbers", "syntax", FORM) from None


def nice(top):
    """A round number a little above the largest value, and a step for the lines behind the chart."""
    if top <= 0:
        return 1.0, 0.25
    rough = top / 4
    base = 10 ** math.floor(math.log10(rough))
    step = next(s * base for s in (1, 2, 2.5, 5, 10) if s * base >= rough * 0.999)
    return step * math.ceil(top / step - 1e-9), step


def decimals(values):
    """As many places as the numbers need, three at most."""
    return max((next(n for n in range(4) if n == 3 or abs(round(v, n) - v) < 1e-9) for v in values), default=0)


class Sheet:
    """Collects the layers of one chart."""

    def __init__(self, w, h, long, look):
        self.w, self.h, self.long, self.look = w, h, long, look
        self.layers, self.n = [], 0
        self.tall = h > w
        self.unit = min(w * 1.22, 0.68 * h) / 100 if self.tall else min(w * 0.6, h) / 100  # An upright film is seen on a phone, so its letters are larger
        self.left, self.right = 0.09 * w, 0.91 * w
        self.top, self.bottom = (0.25 * h, 0.75 * h) if self.tall else (0.21 * h, 0.89 * h)

    def add(self, kind, **k):
        self.n += 1
        row = dict(id=k.pop("id", f"{kind}{self.n}"), type=kind, **k)
        self.layers.append(row)
        return row

    def text(self, text, x, y, size, ink=None, bold=False, **k):
        font = self.look["font"]
        return self.add("text", text=text, x=round(x, 1), y=round(y, 1), size=round(size * self.unit, 1), fill=ink or self.look["ink"], **({"font": font + (" Bold" if bold and " " not in font.strip() else "")} if font else {}), **k)

    def head(self, title):
        if self.look["back"]:
            up, down = self.top - 13.5 * self.unit, self.bottom + 5.5 * self.unit
            self.layers.insert(0, dict(id="back", type="rect", x=self.w / 2, y=round((up + down) / 2, 1), w=round(0.94 * self.w, 1), h=round(down - up, 1), radius=round(2.2 * self.unit), fill=self.look["back"]))
        if title:
            size = min(5.2, 0.82 * self.w / self.unit / (0.56 * max(1, len(title))))
            self.text(title, self.left, self.top - 7.6 * self.unit, size, bold=True, origin="left", enter=dict(how="rise", at=0.0, time=0.45, y=24))

    def tick(self, value, places):
        text = f"{value:,.{places}f}"
        return self.look["unit"].replace("{}", text) if "{}" in self.look["unit"] else text + self.look["unit"]


def fitting(s, names, room, most):
    """The largest letters, up to most, with which every name fits into the room."""
    return min(most, room / (0.57 * max(1, *(len(n) for n in names), 1)) / s.unit)


def pattern(unit):
    return unit if "{}" in unit else "{}" + unit


def grow(at, long, start, end):
    return dict(keys=[[round(at, 3), round(start, 2)], [round(at + long, 3), round(end, 2), "snappy"]])


def ink_of(s, name, highlight):
    if highlight is None:
        return s.look["color"]
    return s.look["color"] if name == highlight else s.look["quiet"]


def column(s, rows, o):
    top, step = nice(max(v for _, v in rows))
    base, high = s.bottom - 5.5 * s.unit, s.bottom - 5.5 * s.unit - s.top
    lines(s, top, step, base, high, o)
    left = s.left + 9 * s.unit
    gap = (s.right - left) / len(rows)
    wide = min(0.62 * gap, 16 * s.unit)
    size = fitting(s, [n for n, _ in rows], 0.94 * gap, 3.6)
    numbers = fitting(s, [s.tick(v, o["places"]) for _, v in rows], 0.98 * gap, 4.0)
    for i, (name, v) in enumerate(rows):
        x, y, at = left + gap * (i + 0.5), v / top * high, 0.25 + i * min(0.12, 0.8 / len(rows))
        r = min(0.9 * s.unit, 0.2 * wide)
        s.add("rect", x=round(x, 1), y=grow(at, o["grow"], base, base - y / 2), w=round(wide, 1), h=grow(at, o["grow"], 0.5, max(1, y)), radius=round(r, 1), fill=ink_of(s, name, o["highlight"]))
        s.text(name, x, base + 3.6 * s.unit, size, s.look["soft"], enter=dict(how="fade", at=round(at, 2), time=0.3))
        s.text(pattern(o["unit"]), x, 0, numbers, bold=True, count=dict(to=v, at=round(at, 3), time=o["grow"], decimals=o["places"], feel="snappy"), enter=dict(how="fade", at=round(at, 2), time=0.2))["y"] = grow(at, o["grow"], base - 2.8 * s.unit, base - y - 2.8 * s.unit)


def lines(s, top, step, base, high, o, right=None):
    """Quiet lines behind the data, with their numbers at the left."""
    n = int(round(top / step))
    for i in range(n + 1):
        y = base - high * i / n
        s.add("rect", x=(s.left + (right or s.right)) / 2 + 3.6 * s.unit, y=round(y, 1), w=round((right or s.right) - s.left - 7.2 * s.unit, 1), h=max(1, round(0.14 * s.unit, 1)), fill=s.look["line"] if i else s.look["soft"], enter=dict(how="fade", at=0.05, time=0.3))
        s.text(s.tick(step * i, decimals([step * j for j in range(n + 1)])), s.left + 5.6 * s.unit, y, 2.8, s.look["soft"], origin="right", enter=dict(how="fade", at=0.05, time=0.3))


def bar(s, rows, o):
    top = max(v for _, v in rows) or 1
    letters = max(len(n) for n, _ in rows)
    gap = (s.bottom - s.top) / len(rows)
    size = min(4.0, 0.34 * gap / s.unit)
    small = fitting(s, [n for n, _ in rows], 0.34 * s.w - 1.8 * s.unit, size)
    label = 0.57 * letters * small * s.unit + 1.8 * s.unit
    left = s.left + label
    long = s.right - left - 2.4 * s.unit - 0.6 * size * s.unit * max(len(s.tick(v, o["places"])) for _, v in rows)
    for i, (name, v) in enumerate(rows):
        y, x, at = s.top + gap * (i + 0.5), max(1.0, v / top * long), 0.25 + i * min(0.12, 0.8 / len(rows))
        s.text(name, left - 1.8 * s.unit, y, small, s.look["ink"], origin="right", enter=dict(how="fade", at=round(at, 2), time=0.3))
        s.add("rect", x=grow(at, o["grow"], left, left + x / 2), y=round(y, 1), w=grow(at, o["grow"], 0.5, x), h=round(min(0.62 * gap, 11 * s.unit), 1), radius=round(min(0.9 * s.unit, 0.14 * gap), 1), fill=ink_of(s, name, o["highlight"]))
        s.text(pattern(o["unit"]), 0, y, size, bold=True, origin="left", count=dict(to=v, at=round(at, 3), time=o["grow"], decimals=o["places"], feel="snappy"), enter=dict(how="fade", at=round(at, 2), time=0.2))["x"] = grow(at, o["grow"], left + 1.6 * s.unit, left + x + 1.6 * s.unit)


def line(s, rows, o, filled=False):
    top, step = nice(max(v for _, v in rows))
    base, high = s.bottom - 5.5 * s.unit, s.bottom - 5.5 * s.unit - s.top
    lines(s, top, step, base, high, o)
    left, right = s.left + 11 * s.unit, s.right - 5 * s.unit
    at = [(left + (right - left) * (i / max(1, len(rows) - 1)), base - v / top * high) for i, (_, v) in enumerate(rows)]
    d = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in at)
    long = max(0.8, o["grow"] * 1.6)
    if filled:
        a = d + f" L{at[-1][0]:.1f} {base:.1f} L{at[0][0]:.1f} {base:.1f} Z"
        s.add("path", d=a, fill={"gradient": [o["color"] + "88", o["color"] + "08"], "angle": 90}, mask=dict(type="rect", x=dict(keys=[[0.3, left - 1], [round(0.3 + long, 3), (left + right) / 2, "gentle"]]), y=round(base - high / 2, 1), w=dict(keys=[[0.3, 1], [round(0.3 + long, 3), right - left + 4, "gentle"]]), h=round(high * 1.2, 1)))
    s.add("path", d=d, stroke=o["color"], width=round(0.75 * s.unit, 1), trim=dict(keys=[[0.3, 0], [round(0.3 + long, 3), 1, "gentle"]]))
    many = max(1, math.ceil((0.57 * 3.2 * max(len(n) for n, _ in rows) + 1.6) * s.unit * max(1, len(rows) - 1) / (right - left)))
    best = max(range(len(rows)), key=lambda i: rows[i][1])
    shown = {0, len(rows) - 1, best} if len(rows) > 8 else set(range(len(rows)))
    if o["highlight"] is not None:
        shown = {i for i, (n, _) in enumerate(rows) if n == o["highlight"]} | {len(rows) - 1}
    total = sum(math.dist(a, b) for a, b in zip(at, at[1:])) or 1
    way = 0.0
    for i, ((x, y), (name, v)) in enumerate(zip(at, rows)):
        way += math.dist(at[i - 1], at[i]) if i else 0
        lo, hi = 0.0, 1.0
        from engine.model import ease

        for _ in range(18):  # When the line passes this point
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if ease(mid, "gentle") < way / total else (lo, mid)
        when = round(0.3 + long * hi, 3)
        if (len(rows) - 1 - i) % many == 0:
            s.text(name, x, base + 3.6 * s.unit, 3.2, s.look["soft"], enter=dict(how="fade", at=0.2, time=0.3))
        if i in shown:
            s.add("ellipse", x=round(x, 1), y=round(y, 1), rx=round(0.95 * s.unit, 1), ry=round(0.95 * s.unit, 1), fill=o["color"], enter=dict(how="grow", at=max(0.0, when - 0.08), time=0.25, feel="overshoot"))
            near = [rows[j][1] for j in (i - 1, i + 1) if 0 <= j < len(rows)]
            low = len(near) == 2 and v < min(near) and y + 6 * s.unit < base  # In a valley the number stands below, where no line passes
            s.text(s.tick(v, o["places"]), x, y + (3.6 if low else -3.6) * s.unit, 3.5, bold=True, enter=dict(how="rise", at=when, time=0.3, y=14))


def area(s, rows, o):
    line(s, rows, o, True)


def ring(cx, cy, r, inner, a, b, n=None):
    """A piece of a ring from one share of the turn to another, 0 at the top, clockwise."""
    n = n or max(2, int((b - a) * 120) + 2)
    at = lambda q, f: (cx + f * math.sin(2 * math.pi * q), cy - f * math.cos(2 * math.pi * q))  # noqa: E731
    outer = [at(a + (b - a) * i / (n - 1), r) for i in range(n)]
    back = [at(b - (b - a) * i / (n - 1), inner) for i in range(n)] if inner else [(cx, cy)]
    return "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in [*outer, *back]) + " Z"


def pie(s, rows, o, inner=0.0):
    total = sum(v for _, v in rows)
    if total <= 0 or any(v < 0 for _, v in rows):
        raise EditError("Shares need numbers above 0", "invalid")
    r = min((s.bottom - s.top) / 2, 0.27 * s.w) if not s.tall else min((s.bottom - s.top - (5 + 5.8 * len(rows)) * s.unit) / 2, 0.3 * s.w)
    cx, cy = (s.left + r + 4 * s.unit, (s.top + s.bottom) / 2) if not s.tall else (s.w / 2, s.top + r)
    a, sweep = 0.0, []
    for i in range(41):  # One hand turns once and uncovers everything
        sweep.append([round(0.25 + o["grow"] * 1.3 * i / 40, 3), ring(cx, cy, 1.1 * r, 0, 0, max(0.0005, 1 - (1 - i / 40) ** 2.2), 48)])
    keys = [sweep[0], *([*k, "linear"] for k in sweep[1:])]
    parts = []
    for i, (name, v) in enumerate(rows):
        b = a + v / total
        ink = SHARES[i % len(SHARES)] if o["highlight"] is None else ink_of(s, name, o["highlight"])
        gap = 0.0016 if len(rows) > 1 else 0
        parts.append(dict(id=f"part{i}", type="path", d=ring(cx, cy, r, inner * r, a + gap, max(a + gap + 1e-4, b - gap)), fill=ink))
        a = b
    s.add("group", children=parts, mask=dict(type="path", keys=keys))
    room = (s.bottom - s.top) / max(4, len(rows)) if not s.tall else min(6.4 * s.unit, (s.bottom - s.top - 2 * r - 4 * s.unit) / len(rows))
    x0 = cx + r + 9 * s.unit if not s.tall else s.w / 2 - 24 * s.unit
    y0 = cy - room * (len(rows) - 1) / 2 if not s.tall else cy + r + 6.5 * s.unit
    size = fitting(s, [n for n, _ in rows], (s.right if not s.tall else s.w / 2 + 25 * s.unit) - x0 - 13 * s.unit, min(3.8, (0.56 if s.tall else 0.42) * room / s.unit))
    for i, (name, v) in enumerate(rows):
        y, at = y0 + i * room, round(0.45 + 0.1 * i, 2)
        ink = SHARES[i % len(SHARES)] if o["highlight"] is None else ink_of(s, name, o["highlight"])
        s.add("rect", x=round(x0, 1), y=round(y, 1), w=round(2.2 * s.unit, 1), h=round(2.2 * s.unit, 1), radius=round(0.6 * s.unit, 1), fill=ink, enter=dict(how="fade", at=at, time=0.3))
        s.text(name, x0 + 3 * s.unit, y, size, origin="left", enter=dict(how="fade", at=at, time=0.3))
        far = (s.right if not s.tall else s.w / 2 + 25 * s.unit)
        s.text("{}%", far, y, size, bold=True, origin="right", count=dict(to=100 * v / total, at=at, time=o["grow"], decimals=0 if all(abs(round(100 * u / total) - 100 * u / total) < 0.05 for _, u in rows) else 1), enter=dict(how="fade", at=at, time=0.2))
    return cx, cy, r, total


def donut(s, rows, o):
    cx, cy, r, total = pie(s, rows, o, 0.62)
    s.text(pattern(o["unit"]), cx, cy, 0.24 * r / s.unit * min(1, 6 / max(3, len(s.tick(total, o["places"])))) + 1.5, bold=True, count=dict(to=total, at=0.3, time=o["grow"] * 1.3, decimals=o["places"]))


def one_number(s, rows, o):
    name, v = rows[0]
    s.text(pattern(o["unit"]), s.w / 2, s.h / 2, min(24, 105 / max(3, len(s.tick(v, o["places"])))), o["color"], bold=True, count=dict(to=v, at=0.15, time=max(0.8, o["grow"] * 1.6), decimals=o["places"]), scale=dict(keys=[[0.15 + max(0.8, o["grow"] * 1.6), 1], [0.28 + max(0.8, o["grow"] * 1.6), 1.06, "ease-out"], [0.5 + max(0.8, o["grow"] * 1.6), 1, "gentle"]]))
    if name:
        s.text(name, s.w / 2, s.h / 2 + 15 * s.unit, 4.6, s.look["soft"], enter=dict(how="rise", at=0.35, time=0.5, y=24))


def progress(s, rows, o):
    name, v = rows[0]
    share = v / 100 if v > 1 or o["unit"].strip("{} ") == "%" else v
    if not 0 <= share <= 1:
        raise EditError("progress shows a share from 0 to 100 percent", "invalid")
    r, long = 24 * s.unit, max(0.8, o["grow"] * 1.5)
    keys = [[round(0.2 + long * i / 40, 3), ring(s.w / 2, s.h / 2, r, 0.8 * r, 0, max(0.0005, share * (1 - (1 - i / 40) ** 2.4)), 72)] for i in range(41)]
    s.add("path", d=ring(s.w / 2, s.h / 2, r, 0.8 * r, 0, 1, 120), fill=s.look["line"])
    s.add("path", keys=[keys[0], *([*k, "linear"] for k in keys[1:])], fill=o["color"])
    s.text("{}%", s.w / 2, s.h / 2, 11, bold=True, count=dict(to=100 * share, at=0.2, time=long, decimals=0 if abs(round(100 * share) - 100 * share) < 0.05 else 1))
    if name:
        s.text(name, s.w / 2, s.h / 2 + r + 7 * s.unit, 4.6, s.look["soft"], enter=dict(how="rise", at=0.35, time=0.5, y=24))


def race(s, rows, o, moments):
    if not moments or len(moments) < 2:
        raise EditError("race needs numbers for several moments", "syntax", 'CHART add race \'{"2023":{"A":3,"B":5},"2024":{"A":9,"B":6}}\' ...')
    most = min(len(rows), 8)
    gap = (s.bottom - s.top - 4 * s.unit) / most
    size = min(3.8, 0.33 * gap / s.unit)
    small = fitting(s, [n for n, _ in rows], 0.32 * s.w - 1.8 * s.unit, size)
    left = s.left + 0.57 * max(len(n) for n, _ in rows) * small * s.unit + 1.8 * s.unit
    long = s.right - left - 2.4 * s.unit - 0.6 * size * s.unit * max(len(s.tick(x, o["places"])) for _, v in rows for x in v)
    n, span = len(moments), max(0.5, s.long - 0.9)
    when = [round(0.3 + span * i / (n - 1), 3) for i in range(n)]
    steps = 6  # Between two moments the bars are sorted several times, so they overtake where they really cross
    fine = [(when[i] + (when[i + 1] - when[i]) * j / steps, i, j / steps) for i in range(n - 1) for j in range(steps)] + [(when[-1], n - 1, 0.0)]
    at = lambda v, i, u: v[i] + ((v[i + 1] if i + 1 < n else v[i]) - v[i]) * u  # noqa: E731
    order = []
    for t, i, u in fine:
        order.append({name: k for k, (name, _) in enumerate(sorted(rows, key=lambda r: -at(r[1], i, u)))})
    tops = [max(at(v, i, u) for _, v in rows) or 1 for _, i, u in fine]
    for k, (name, v) in enumerate(rows):
        ink = SHARES[k % len(SHARES)] if o["highlight"] is None else ink_of(s, name, o["highlight"])
        ys, ws, seen = [], [], []
        for m, (t, i, u) in enumerate(fine):
            place = order[m][name]
            ys.append([round(t, 3), round(s.top + gap * (min(place, most + 0.6) + 0.5), 1)])
            ws.append([round(t, 3), round(max(1.0, at(v, i, u) / tops[m] * long), 1)])
            seen.append([round(t, 3), 1 if place < most else 0])
        flow = lambda q: [q[0], *([*r, "linear"] for r in q[1:])]  # noqa: E731
        y = dict(keys=[ys[0], *([*r, "gentle"] for r in ys[1:])])
        show = dict(keys=flow(seen)) if any(not r[1] for r in seen) else 1
        s.add("rect", x=dict(keys=flow([[t, left + w / 2] for t, w in ws])), y=y, w=dict(keys=flow(ws)), h=round(0.66 * gap, 1), radius=round(0.7 * s.unit, 1), fill=ink, opacity=show)
        s.text(name, left - 1.8 * s.unit, 0, small, origin="right", opacity=show)["y"] = y
        row = s.text(pattern(o["unit"]), 0, 0, size, bold=True, origin="left", opacity=show, count=dict(keys=[[round(t, 3), round(at(v, i, u), 4)] for t, i, u in fine], decimals=o["places"]))
        row["x"], row["y"] = dict(keys=flow([[t, left + w + 1.6 * s.unit] for t, w in ws])), y
    for i, name in enumerate(moments):
        a, b = when[i] - (0.5 * (when[i] - when[i - 1]) if i else when[i]), when[i] + (0.5 * (when[i + 1] - when[i]) if i < n - 1 else 99)
        s.text(name, s.right, s.bottom + 1.5 * s.unit, 9, s.look["quiet"], bold=True, origin="right", **({"in": round(a, 3)} if a > 0 else {}), **({"out": round(b, 3)} if i < n - 1 else {}))


DRAW = dict(column=column, bar=bar, line=line, area=area, pie=pie, donut=donut, number=one_number, progress=progress)


def command(p, a, root, add, editable, notes):
    if not a or a.pop(0).lower() != "add" or len(a) < 2:
        raise EditError("CHART has no such form", "syntax", FORM)
    kind, data = a.pop(0).lower(), a.pop(0)
    if kind not in KINDS:
        raise EditError(f"There is no chart '{kind}'", "syntax", "Charts: " + ", ".join(KINDS), closest(kind, KINDS))
    rows, moments = read(data, root)
    if not rows or (kind != "race" and moments):
        raise EditError("One number for each name is needed here. Several moments belong to race" if moments else "There are no numbers", "syntax", FORM)
    most = dict(column=16, bar=14, line=400, area=400, pie=8, donut=8, number=1, progress=1, race=40)[kind]
    if len(rows) > most:
        raise EditError(f"{kind} shows {most} values at most, and there are {len(rows)}", "out_of_range", "Add the small ones together, or take bar or line")
    if kind in ("column", "bar", "line", "area") and any(v < 0 for _, v in rows):
        raise EditError("Numbers below 0 cannot be shown by this chart", "invalid")
    d = options(a)
    k = d.pop("as", "chart" + str(len(p["clips"]) + 1))
    d.setdefault("on", next((t for t, r in p["tracks"].items() if r["type"] == "text"), "T1"))
    long = seconds(d.setdefault("dur", "4"), p)
    title, unit, color = d.pop("title", ""), d.pop("unit", ""), d.pop("color", "#36c5b0")
    highlight, back, ink = d.pop("highlight", None), d.pop("back", "#10171dee"), d.pop("ink", None)
    from PIL import ImageColor

    if back.lower() == "none":
        back = None
    light = back and sum(ImageColor.getrgb(back)[:3]) > 400
    ink = ink or ("#16202a" if light else "#f2f6f8")
    ImageColor.getrgb(ink), ImageColor.getrgb(color)
    rgb = ImageColor.getrgb(ink)[:3]
    faint = lambda k_: "#%02x%02x%02x%02x" % (*rgb, k_)  # noqa: E731
    values = [x for _, v in rows for x in (v if isinstance(v, list) else [v])]
    places = int(number(d.pop("decimals"))) if "decimals" in d else decimals(values)
    if highlight is not None and highlight not in [n for n, _ in rows]:
        raise EditError(f"There is no value called '{highlight}'", "not_found", suggestions=closest(highlight, [n for n, _ in rows]))
    look = dict(ink=ink, soft=faint(170), line=faint(34), quiet=faint(78), back=back, color=color, unit=unit, font=d.pop("font", None))
    o = dict(unit=unit, places=min(6, max(0, places)), color=color, highlight=highlight, grow=min(max(0.2, seconds(d.pop("grow", "0.9"), p)), max(0.3, 0.6 * long)))
    s = Sheet(p["width"], p["height"], long, look)
    race(s, rows, o, moments) if kind == "race" else DRAW[kind](s, rows, o)
    s.head(title)
    from .scenes import store

    name, n = k, 2
    while name in p.get("scenes", {}):
        name, n = f"{k}-{n}", n + 1
    store(p, name, dict(size=[p["width"], p["height"]], duration=long, layers=s.layers), root)
    add(p, k, "scene", "", d)
    p["clips"][k]["scene"] = name
    return [k]
