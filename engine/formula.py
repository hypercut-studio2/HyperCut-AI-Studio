"""Formulas from text: powers, indices, fractions, roots, sums and integrals with limits.

    e^{i\\pi} + 1 = 0        \\frac{a}{b}        \\sqrt{x^2 + y^2}        \\int_0^\\infty e^{-x^2} dx

The notation is that of TeX, reduced to what fits into one line of a film. The result is a list of
outlines, one for every sign, so a scene can fill them, trace them, let them glow, or write them one
after the other. The font is only needed while a formula is made, not when it is drawn."""

import math, os
from functools import lru_cache
from pathlib import Path

import numpy as np

GREEK = dict(zip("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho varsigma sigma tau upsilon phi chi psi omega".split(), "αβγδεζηθικλμνξοπρςστυφχψω"))
GREEK |= dict(Gamma="Γ", Delta="Δ", Theta="Θ", Lambda="Λ", Xi="Ξ", Pi="Π", Sigma="Σ", Upsilon="Υ", Phi="Φ", Psi="Ψ", Omega="Ω", varepsilon="ε", vartheta="ϑ", varphi="φ", varrho="ϱ", varpi="ϖ")
SIGNS = dict(
    infty="∞", partial="∂", nabla="∇", hbar="ℏ", ell="ℓ", Re="ℜ", Im="ℑ", aleph="ℵ", forall="∀", exists="∃", emptyset="∅", angle="∠", degree="°", prime="′", ldots="…", dots="…", cdots="⋯", vdots="⋮", triangle="△", square="□", star="⋆", bullet="•", checkmark="✓",
)  # fmt: skip
BINARY = dict(cdot="⋅", times="×", div="÷", pm="±", mp="∓", ast="∗", circ="∘", cup="∪", cap="∩", wedge="∧", vee="∨", oplus="⊕", otimes="⊗", setminus="∖")
RELATION = dict(
    leq="≤", le="≤", geq="≥", ge="≥", neq="≠", ne="≠", approx="≈", equiv="≡", sim="∼", simeq="≃", cong="≅", propto="∝", to="→", rightarrow="→", leftarrow="←", mapsto="↦", Rightarrow="⇒", Leftarrow="⇐", iff="⇔", leftrightarrow="↔", longrightarrow="⟶", subset="⊂", supset="⊃", subseteq="⊆", supseteq="⊇", ll="≪", gg="≫", mid="∣", parallel="∥", perp="⊥", notin="∉", ni="∋",
)  # fmt: skip
RELATION["in"] = "∈"
LARGE = dict(sum="∑", prod="∏", int="∫", iint="∬", iiint="∭", oint="∮", bigcup="⋃", bigcap="⋂", coprod="∐")
WORDS = "sin cos tan cot sec csc arcsin arccos arctan sinh cosh tanh ln log lg exp lim max min sup inf det dim ker arg deg gcd mod".split()
BELOW = {"lim", "max", "min", "sup", "inf", "det", "gcd", "∑", "∏", "⋃", "⋂", "∐"}  # Their limits stand above and below
FENCES = {"(": "(", ")": ")", "[": "[", "]": "]", "|": "|", ".": "", "/": "/", "langle": "⟨", "rangle": "⟩", "lfloor": "⌊", "rfloor": "⌋", "lceil": "⌈", "rceil": "⌉", "{": "{", "}": "}", "lbrace": "{", "rbrace": "}", "vert": "|", "Vert": "‖"}
SPACES = {",": 0.17, ":": 0.22, ";": 0.28, " ": 0.25, "!": -0.17, "quad": 1.0, "qquad": 2.0}
ACCENTS = "hat bar vec dot ddot tilde overline underline".split()
RULE, AXIS = 0.045, 0.25  # Thickness of a line and height of the middle, in sizes of the letters
FONTS = ("STIX Two Math", "Latin Modern Math", "XITS Math", "Libertinus Math", "TeX Gyre Termes Math", "Asana Math")
PLAIN = ("Times New Roman", "DejaVu Serif", "Liberation Serif", "Georgia", "Noto Serif")
LONGEST = 600
MISSING = {"⋅": "·", "∗": "*", "∣": "|", "∼": "~", "∖": "\\", "⋯": "…", "ℏ": "h", "ℓ": "l", "⋆": "*", "⟶": "→", "ϱ": "ρ", "ϖ": "π", "′": "'", "−": "-"}


# ---------------------------------------------------------------- reading


class Reader:
    """Turns text into a tree of ("kind", ...) rows."""

    def __init__(self, text):
        self.text, self.at = text, 0

    def fail(self, message):
        raise ValueError(f"{message}, at character {min(self.at + 1, len(self.text))} of the formula")

    def peek(self):
        while self.at < len(self.text) and self.text[self.at].isspace():
            self.at += 1
        return self.text[self.at] if self.at < len(self.text) else ""

    def name(self):
        """The word after a backslash, or the single sign."""
        self.at += 1
        start = self.at
        while self.at < len(self.text) and self.text[self.at].isascii() and self.text[self.at].isalpha():
            self.at += 1
        if self.at == start:
            self.at += 1
        return self.text[start : self.at]

    def group(self):
        """One argument: {...} or a single sign."""
        ch = self.peek()
        if not ch:
            self.fail("Something is missing")
        if ch == "{":
            self.at += 1
            rows = self.rows("}")
            return rows
        if ch in "}^_":
            self.fail(f"'{ch}' stands alone")
        return [self.one()]

    def rows(self, stop=""):
        out = []
        while True:
            ch = self.peek()
            if not ch:
                if stop:
                    self.fail(f"A '{stop}' is missing")
                return out
            if ch == stop:
                self.at += 1
                return out
            if ch == "}":
                self.fail("There is one '}' too many")
            if ch in "^_'":
                base = out.pop() if out and out[-1][0] not in ("space",) else ("group", [])
                out.append(self.scripts(base))
                continue
            row = self.one()
            if row[0] == "right":
                self.fail("\\right without \\left")
            out.append(row)

    def scripts(self, base):
        above, below = (base[2], base[3]) if base[0] == "script" else (None, None)
        base = base[1] if base[0] == "script" else base
        while (ch := self.peek()) and ch in "^_'":
            self.at += 1
            if ch == "'":
                above = [*(above or []), ("sign", "′", "ord")]
            elif ch == "^":
                if above and above[-1] != ("sign", "′", "ord"):
                    self.fail("Two powers stand at one sign. Put the first into {}")
                above = [*(above or []), *self.group()]
            else:
                if below:
                    self.fail("Two indices stand at one sign")
                below = self.group()
        return ("script", base, above, below)

    def one(self):
        ch = self.peek()
        if ch == "{":
            self.at += 1
            return ("group", self.rows("}"))
        if ch != "\\":
            self.at += 1
            if ch == "-":
                return ("sign", "−", "bin")
            if ch == "*":
                return ("sign", "⋅", "bin")
            kind = "bin" if ch in "+−±×÷⋅·∘" else "rel" if ch in "=<>≤≥≠≈≡∼∝→←↦⇒⇔∈∉⊂⊆⊃:" else "open" if ch in "([⟨⌊⌈" else "close" if ch in ")]⟩⌋⌉!" else "punct" if ch in ",;" else "large" if ch in LARGE.values() else "ord"
            return ("sign", ch, kind)
        name = self.name()
        if name in GREEK:
            return ("sign", GREEK[name], "ord")
        for table, kind in ((SIGNS, "ord"), (BINARY, "bin"), (RELATION, "rel"), (LARGE, "large")):
            if name in table:
                return ("sign", table[name], kind)
        if name in SPACES:
            return ("space", SPACES[name])
        if name in WORDS:
            return ("word", name)
        if name in ("frac", "dfrac", "tfrac"):
            return ("frac", self.group(), self.group())
        if name == "sqrt":
            index = None
            if self.peek() == "[":
                self.at += 1
                index = self.rows("]")
            return ("root", self.group(), index)
        if name in ("text", "mathrm", "operatorname", "mathbf", "textbf"):
            if self.peek() != "{":
                self.fail(f"\\{name} needs {{...}}")
            stop = self.text.find("}", self.at)
            if stop < 0:
                self.fail("A '}' is missing")
            words = self.text[self.at + 1 : stop]
            self.at = stop + 1
            return ("word", words) if name == "operatorname" else ("text", words)
        if name in ACCENTS:
            return ("accent", name, self.group())
        if name == "left":
            return self.fence()
        if name == "right":
            return ("right",)
        if name in FENCES:
            return ("sign", FENCES[name], "open" if name.startswith("l") or name == "{" else "close" if name.startswith("r") or name == "}" else "ord")
        if name in ("%", "&", "#", "$", "_"):
            return ("sign", name, "ord")
        if name in ("displaystyle", "limits", "nolimits", "big", "Big", "bigg", "Bigg"):
            return ("space", 0.0)
        import difflib

        known = [*GREEK, *SIGNS, *BINARY, *RELATION, *LARGE, *WORDS, *ACCENTS, "frac", "sqrt", "text", "left", "right"]
        near = difflib.get_close_matches(name, known, 1, 0.6)
        self.fail(f"\\{name} is not known" + (f". Did you mean \\{near[0]}?" if near else ""))

    def side(self):
        ch = self.peek()
        if ch == "\\":
            name = self.name()
        else:
            name = ch
            self.at += 1
        if name not in FENCES:
            self.fail(f"'{name}' is no bracket")
        return FENCES[name]

    def fence(self):
        first, rows = self.side(), []
        while True:
            ch = self.peek()
            if not ch:
                self.fail("\\right is missing")
            if ch in "^_'":
                base = rows.pop() if rows else ("group", [])
                rows.append(self.scripts(base))
                continue
            if ch == "}":
                self.fail("There is one '}' too many")
            row = self.one()
            if row[0] == "right":
                return ("fence", first, rows, self.side())
            rows.append(row)


# ---------------------------------------------------------------- letters


class Face:
    """The outlines of one font, in sizes of the letters and with y upwards."""

    def __init__(self, path, number=0):
        from fontTools.ttLib import TTFont

        self.font = TTFont(path, lazy=True, fontNumber=number)
        self.map, self.glyphs, self.em = self.font.getBestCmap(), self.font.getGlyphSet(), self.font["head"].unitsPerEm
        self.math, self.seen = 0x1D44E in self.map, {}

    def has(self, ch):
        return ord(ch) in self.map

    def draw(self, ch, italic=False):
        """(contours, advance) of one sign."""
        key = ch, italic
        if key not in self.seen:
            self.seen[key] = self.made(ch, italic)
        return self.seen[key]

    def made(self, ch, italic):
        code, slant = ord(ch), 0.0
        if italic:
            fine = slanted(ch)
            if fine and fine in self.map:
                code = fine
            elif ch.isalpha():
                slant = 0.2
        if code not in self.map and MISSING.get(ch) and ord(MISSING[ch]) in self.map:
            code = ord(MISSING[ch])
        if code not in self.map:
            raise ValueError(f"The font has no sign '{ch}'. Name another one with FONT, for example STIX Two Math")
        glyph = self.glyphs[self.map[code]]
        pen = Flat(self.glyphs)
        glyph.draw(pen)
        out = [np.array(c, float) / self.em for c in pen.out if len(c) > 2]
        if slant:
            out = [np.column_stack([c[:, 0] + slant * c[:, 1], c[:, 1]]) for c in out]
        return out, glyph.width / self.em


def slanted(ch):
    """The code of the mathematical italic of a letter."""
    if "a" <= ch <= "z":
        return 0x210E if ch == "h" else 0x1D44E + ord(ch) - ord("a")
    if "A" <= ch <= "Z":
        return 0x1D434 + ord(ch) - ord("A")
    if "α" <= ch <= "ω":
        return 0x1D6FC + ord(ch) - ord("α")
    return {"∂": 0x1D715, "ϑ": 0x1D717, "ϱ": 0x1D71A, "ϖ": 0x1D71B}.get(ch)


def Flat(glyphs):
    """A pen that turns curves into short straight pieces."""
    from fontTools.pens.basePen import BasePen

    class Pen(BasePen):
        def __init__(self):
            super().__init__(glyphs)
            self.out = []

        def _moveTo(self, p):
            self.out.append([p])

        def _lineTo(self, p):
            self.out[-1].append(p)

        def _curveToOne(self, a, b, c):
            o = self.out[-1][-1]
            n = max(3, min(12, int(math.sqrt(math.dist(o, a) + math.dist(a, b) + math.dist(b, c)) / 4)))
            for i in range(1, n + 1):
                u = i / n
                self.out[-1].append(tuple((1 - u) ** 3 * o[k] + 3 * u * (1 - u) ** 2 * a[k] + 3 * u * u * (1 - u) * b[k] + u**3 * c[k] for k in (0, 1)))

        def _qCurveToOne(self, a, b):
            o = self.out[-1][-1]
            n = max(2, min(9, int(math.sqrt(math.dist(o, a) + math.dist(a, b)) / 4)))
            for i in range(1, n + 1):
                u = i / n
                self.out[-1].append(tuple((1 - u) ** 2 * o[k] + 2 * u * (1 - u) * a[k] + u * u * b[k] for k in (0, 1)))

    return Pen()


@lru_cache(8)
def face(path, number, stamp):
    return Face(path, number)


def chosen(root, name=None):
    """The font for formulas: the one that is named, one made for mathematics, or any with serifs."""
    from . import fonts

    if name:
        found = fonts.pick(root, name)[0]["path"]
        return str(found), 0
    for names in (FONTS, None, PLAIN):
        if names is None:
            for p in (Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/cambria.ttc",):
                if p.is_file():
                    return str(p), 1
            continue
        got = fonts.handy(root, list(names), "x=1")
        if got:
            return str(fonts.pick(root, got)[0]["path"]), 0
    raise ValueError("No font for formulas was found. Name one with FONT")


# ---------------------------------------------------------------- setting


class Box:
    """Signs with their place. h lies above the line, d below it."""

    def __init__(self, w=0.0, h=0.0, d=0.0, items=()):
        self.w, self.h, self.d, self.items = w, h, d, list(items)

    def put(self, other, x=0.0, y=0.0):
        self.items += [[c + [x, y] for c in item] for item in other.items]
        self.h, self.d = max(self.h, other.h + y), max(self.d, other.d - y)

    def bounds(self):
        points = [c for item in self.items for c in item]
        if not points:
            return 0.0, 0.0, 0.0, 0.0
        p = np.vstack(points)
        return *p.min(0), *p.max(0)


def ribbon(points, widths):
    """A bent bar as one outline. widths has one entry for each straight piece."""
    p = np.asarray(points, float)
    d = np.diff(p, axis=0)
    d /= np.hypot(*d.T)[:, None]
    n = np.column_stack([-d[:, 1], d[:, 0]]) * (np.asarray(widths)[:, None] / 2)
    sides = []
    for s in (1, -1):
        row = [p[0] + s * n[0]]
        for i in range(1, len(p) - 1):  # Where the edges of two pieces meet
            a, b = p[i] + s * n[i - 1], p[i] + s * n[i]
            m = np.column_stack([d[i - 1], -d[i]])
            det = np.linalg.det(m)
            u = np.linalg.solve(m, b - a)[0] if abs(det) > 1e-6 else 0.0
            row.append(a + d[i - 1] * max(-3 * widths[i], min(3 * widths[i], u)))
        row.append(p[-1] + s * n[-1])
        sides.append(row)
    return np.array([*sides[0], *sides[1][::-1]])


def rule(x, y, w, t):
    return np.array([[x, y], [x + w, y], [x + w, y + t], [x, y + t]], float)


class Setter:
    def __init__(self, face):
        self.face = face

    def sign(self, ch, size, italic=False):
        shape, wide = self.face.draw(ch, italic)
        shape = [c * size for c in shape]
        y = np.vstack(shape)[:, 1] if shape else np.zeros(1)
        x = np.vstack(shape)[:, 0] if shape else np.zeros(1)
        return Box(max(wide * size, float(x.max())), max(0.0, float(y.max())), max(0.0, -float(y.min())), [shape] if shape else [])

    def grown(self, ch, size, low, high):
        """A bracket that reaches from one height to another."""
        if not ch:
            return Box(0.08 * size)
        b = self.sign(ch, size)
        tall, need = b.h + b.d, high - low
        k = max(1.0, need / max(1e-6, tall))
        out = Box(0, high, -low)
        wide = min(1.35, k**0.35)
        for item in b.items:
            out.items.append([np.column_stack([c[:, 0] * wide, (c[:, 1] + b.d) * k + (low if k > 1 else (low + high) / 2 - tall / 2)]) for c in item])
        out.w = b.w * wide
        return out

    def words(self, text, size, italic=False):
        out, x = Box(), 0.0
        for ch in text:
            if ch == " ":
                x += 0.27 * size
                continue
            b = self.sign(ch, size, italic)
            out.put(b, x)
            x += self.face.draw(ch, italic)[1] * size
        out.w = x
        return out

    def row(self, rows, size, depth=0):
        """Rows side by side, with the usual space around = and +."""
        out, x, last = Box(), 0.0, None
        air = 1.0 if depth == 0 else 0.35
        for i, r in enumerate(rows):
            kind = self.kind(r)
            if kind == "bin" and (last in (None, "bin", "rel", "open", "punct", "large", "word") or i == len(rows) - 1):
                kind = "ord"  # A sign in front of a number
            gap = 0.0
            if last is not None and kind != "space" and last != "space":
                if "rel" in (kind, last) and kind != last:
                    gap = 0.28 * air
                elif "bin" in (kind, last):
                    gap = 0.22 * air
                elif last == "punct":
                    gap = 0.17
                elif last == "word" and kind not in ("open", "close", "punct") or kind == "word" and last not in ("open",):
                    gap = 0.17
                elif last == "large" or kind == "large" and last != "open":
                    gap = 0.12
                elif "tall" in (kind, last):
                    gap = 0.08
            x += gap * size
            if kind == "space":
                x += r[1] * size
                last = last if r[1] == 0 else "space"
                continue
            b = self.set(r, size, depth)
            out.put(b, x)
            x += b.w
            last = kind
        out.w = x
        return out

    def kind(self, r):
        if r[0] == "sign":
            return r[2]
        if r[0] == "script":
            return self.kind(r[1])
        return dict(space="space", word="word", frac="tall", root="ord", fence="tall").get(r[0], "ord")

    def set(self, r, size, depth):
        what = r[0]
        if what == "sign":
            if r[2] == "large":
                return self.large(r[1], size)
            italic = r[1].isalpha() and r[2] == "ord" and not ("Α" <= r[1] <= "Ω") and r[1] not in "∞ℏℓℜℑℵ"
            return self.sign(r[1], size, italic or r[1] == "∂")
        if what == "group":
            return self.row(r[1], size, depth)
        if what in ("text", "word"):
            return self.words(r[1], size)
        if what == "script":
            return self.script(r, size, depth)
        if what == "frac":
            return self.frac(r, size, depth)
        if what == "root":
            return self.root(r, size, depth)
        if what == "fence":
            body = self.row(r[2], size, depth)
            mid = AXIS * size
            reach = max(body.h - mid, body.d + mid, 0.42 * size) + 0.06 * size
            out, x = Box(), 0.0
            for part in (self.grown(r[1], size, mid - reach, mid + reach), body, self.grown(r[3], size, mid - reach, mid + reach)):
                out.put(part, x)
                x += part.w + (0.03 * size)
            out.w = x
            return out
        if what == "accent":
            return self.accent(r, size, depth)
        raise ValueError(f"Unknown part {what}")

    def large(self, ch, size):
        """Sums and integrals are larger than letters and lie around the middle of the line."""
        b = self.sign(ch, size * (1.45 if ch in "∑∏⋃⋂∐" else 1.6))
        out, shift = Box(b.w), AXIS * size - (b.h - b.d) / 2
        out.put(b, 0, shift)
        out.w = b.w
        return out

    def script(self, r, size, depth):
        base, above, below = r[1], r[2], r[3]
        b = self.set(base, size, depth)
        small = size * (0.7 if depth == 0 else 0.72)
        up = self.row(above, small, depth + 1) if above else None
        down = self.row(below, small, depth + 1) if below else None
        name = base[1] if base[0] in ("sign", "word") else None
        if name in BELOW and depth == 0:
            wide = max(x.w for x in (b, up, down) if x)
            out = Box()
            out.put(b, (wide - b.w) / 2)
            if up:
                out.put(up, (wide - up.w) / 2, b.h + 0.13 * size + up.d)
            if down:
                out.put(down, (wide - down.w) / 2, -b.d - 0.14 * size - down.h)
            out.w = wide
            return out
        integral = name in "∫∬∭∮" if name else False
        single = base[0] in ("sign", "word") and not integral
        rise = max(0.40 * size, (0.40 * size if single else b.h - 0.27 * small))
        fall = max(0.16 * size, 0.0 if single else b.d + 0.10 * small)
        if integral:
            rise, fall = b.h - 0.5 * small, b.d + 0.02 * small
        if above and all(x == ("sign", "′", "ord") for x in above):
            rise *= 0.62  # A prime stands high by itself
        elif up:
            rise = max(rise, up.d + 0.22 * size)
        if up and down:
            fall = max(fall, 0.24 * size)
            gap = (rise - up.d) - (down.h - fall)
            if gap < 0.1 * size:
                fall += 0.1 * size - gap
        out, x = Box(), b.w + 0.03 * size
        out.put(b)
        lean = 0.0
        if integral and self.face.math:
            lean = -0.32 * b.w
        if up:
            out.put(up, x + (0.02 * size if integral else 0), rise)
        if down:
            out.put(down, x + lean - (0.02 * size if not integral else 0), -fall)
        out.w = max(b.w, x + (up.w if up else 0), x + lean + (down.w if down else 0)) + 0.03 * size
        return out

    def frac(self, r, size, depth):
        inner = size * (0.96 if depth == 0 else 0.8)
        top, low = self.row(r[1], inner, depth + 1 if depth else 0), self.row(r[2], inner, depth + 1 if depth else 0)
        t, mid = RULE * size, AXIS * size
        wide = max(top.w, low.w) + 0.2 * size
        out = Box()
        out.put(top, (wide - top.w) / 2, mid + t / 2 + 0.13 * size + top.d)
        out.put(low, (wide - low.w) / 2, mid - t / 2 - 0.13 * size - low.h)
        out.items.append([rule(0, mid - t / 2, wide, t)])
        out.w = wide
        return out

    def root(self, r, size, depth):
        body = self.row(r[1], size, depth)
        t, gap = RULE * size, 0.12 * size
        low, high = -body.d - 0.04 * size, max(body.h, 0.55 * size) + gap
        tall = high - low
        lead = 0.0
        out = Box()
        if r[2]:
            index = self.row(r[2], 0.55 * size, depth + 2)
            lead = max(0.0, index.w - 0.28 * size)
            out.put(index, max(0.0, 0.28 * size - index.w), low + 0.55 * tall + index.d)
        a = lead
        wide = 0.56 * size + 0.05 * (tall - size if tall > size else 0)
        points = [(a, low + 0.42 * min(tall, 1.3 * size)), (a + 0.13 * size, low + 0.50 * min(tall, 1.3 * size)), (a + 0.30 * size, low + 0.02 * size), (a + wide, high + t / 2), (a + wide + body.w + 0.1 * size, high + t / 2)]
        out.items.append([ribbon(points, [t, 2.1 * t, t, t])])
        out.put(body, a + wide + 0.05 * size)
        out.h, out.d = max(out.h, high + t), max(out.d, -low)
        out.w = a + wide + body.w + 0.13 * size
        return out

    def accent(self, r, size, depth):
        name, body = r[1], self.row(r[2], size, depth)
        out = Box()
        out.put(body)
        out.w, t, mid = body.w, RULE * size, body.w / 2 + 0.03 * size
        top = body.h + 0.09 * size
        if name in ("bar", "overline"):
            out.items.append([rule(0.02 * size, top, body.w - 0.04 * size, t)])
        elif name == "underline":
            out.items.append([rule(0, -body.d - 0.1 * size, body.w, t)])
            out.d = body.d + 0.12 * size
        elif name == "hat":
            w = min(0.5 * size, max(0.3 * size, body.w * 0.6)) / 2
            out.items.append([ribbon([(mid - w, top), (mid, top + 0.14 * size), (mid + w, top)], [t, t])])
        elif name == "tilde":
            w = min(0.5 * size, max(0.32 * size, body.w * 0.7)) / 2
            u = np.linspace(-1, 1, 14)
            out.items.append([ribbon(np.column_stack([mid + w * u, top + 0.05 * size + 0.045 * size * np.sin(-u * math.pi)]), [t] * 13)])
        elif name in ("dot", "ddot"):
            for dx in (0,) if name == "dot" else (-0.1 * size, 0.1 * size):
                a = np.linspace(0, 2 * math.pi, 16, endpoint=False)
                out.items.append([np.column_stack([mid + dx + 0.05 * size * np.cos(a), top + 0.05 * size + 0.05 * size * np.sin(a)])])
        elif name == "vec":
            w, y = max(0.42 * size, body.w * 0.9) / 2, top + 0.07 * size
            out.items.append([rule(mid - w, y - t / 2, 2 * w - 0.05 * size, t)])
            out.items.append([ribbon([(mid + w - 0.13 * size, y + 0.085 * size), (mid + w, y), (mid + w - 0.13 * size, y - 0.085 * size)], [t, t])])
        out.h = max(out.h, top + 0.16 * size)
        return out


def outlines(root, text, size=80.0, font=None, align="center"):
    """(parts, box): every sign as path data around the middle of the formula, and [left, top, right, bottom]."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("The formula is empty")
    if len(text) > LONGEST:
        raise ValueError(f"A formula has up to {LONGEST} characters. Put a longer one into several layers")
    path, number = chosen(root, font)
    setter = Setter(face(path, number, os.stat(path).st_mtime_ns))
    lines = [Reader(line).rows() for line in text.replace("\\\\", "\n").split("\n") if line.strip()]
    boxes = [setter.row(rows, 1.0) for rows in lines]
    if not any(b.items for b in boxes):
        raise ValueError("The formula shows nothing")
    page, y = Box(), 0.0
    wide = max(b.w for b in boxes)
    for i, b in enumerate(boxes):
        if i:
            y -= boxes[i - 1].d + b.h + 0.35
        page.put(b, dict(left=0.0, right=wide - b.w).get(align, (wide - b.w) / 2), y)
    x0, y0, x1, y1 = page.bounds()
    mx = dict(left=x0, right=x1).get(align, (x0 + x1) / 2)
    my = (y0 + y1) / 2
    parts = []
    for item in page.items:
        d = []
        for c in item:
            q = np.column_stack([(c[:, 0] - mx) * size, (my - c[:, 1]) * size])
            d.append("M" + "L".join(f"{x:.2f} {y:.2f}" for x, y in q) + "Z")
        parts.append("".join(d))
    return parts, [round(float(v) * size, 2) for v in (x0 - mx, my - y1, x1 - mx, my - y0)]


def walk(rows):
    for r in rows:
        if isinstance(r, dict):
            yield r
            yield from walk(r.get("children") or [])


def settle(root, doc):
    """Make the outlines of all formulas in a scene whose text, size or font is new."""
    for r in walk(doc.get("layers") or []):
        if r.get("type") != "formula":
            continue
        want = [r.get("tex"), r.get("size", 80), r.get("font"), r.get("align", "center")]
        if r.get("made") == want and r.get("parts"):
            continue
        if not isinstance(want[1], (int, float)) or not 4 <= want[1] <= 2000:
            raise ValueError("The size of a formula is a number from 4 to 2000. Use scale to change it over time")
        r["parts"], r["box"] = outlines(root, want[0], float(want[1]), want[2], want[3])
        r["made"] = want
