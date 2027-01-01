"""Fonts by name. Looks in the workspace, in a font library folder and in the system.

The library is any folder tree of font files: HC_FONTS, or "fonts x hypercut" beside the
program. It is only read. A font that a project uses is copied to its fonts/ folder, so
the project keeps working when the library moves.
"""

import base64, difflib, hashlib, json, os, re, sys, threading, time, uuid
from pathlib import Path
import cv2 as cv
import freetype
import numpy as np
from fontTools.unicodedata import script
from PIL import ImageFont
from . import store

SUFFIXES = (".ttf", ".otf", ".ttc", ".woff", ".woff2")
FOLDER = "fonts x hypercut"
SYSTEM = """C:/Windows/Fonts /System/Library/Fonts/Supplemental /System/Library/Fonts
/Library/Fonts /usr/share/fonts""".split("\n")
SYSTEM = [s for line in SYSTEM for s in line.split(" ")]
VERSION = 3
WEIGHTS = dict(
    hairline=100, thin=100, extralight=200, ultralight=200, light=300, regular=400,
    normal=400, book=400, roman=400, medium=500, semibold=600, demibold=600, demi=600,
    extrabold=800, ultrabold=800, bold=700, black=900, heavy=900,
)  # fmt: skip
SLANTS = ("italic", "oblique")
SCRIPTS = dict(
    latin="A", greek="Ω", cyrillic="Ж", devanagari="क", bengali="ক", tamil="க",
    telugu="క", kannada="ಕ", malayalam="ക", gujarati="ક", gurmukhi="ਕ", sinhala="ක",
    arabic="ب", hebrew="א", thai="ก", khmer="ក", lao="ກ", myanmar="က", ethiopic="አ",
    georgian="ა", armenian="Ա", japanese="あ", korean="가", chinese="的",
)  # fmt: skip
ALIKE = dict(
    handwritten="script", handwriting="script", cursive="script", calligraphy="script",
    signature="script", brush="script", scary="horror", spooky="horror", cowboy="western",
    scifi="futuristic", tech="futuristic", gaming="futuristic", kids="playful", cute="playful",
    fun="playful", vintage="retro", movie="cinematic", trailer="cinematic", gothic="medieval",
    premium="luxury", military="stencil", arcade="pixel", narrow="condensed", tall="condensed",
    compressed="condensed", extended="wide", monospace="mono", monospaced="mono",
    code="mono", typewriter="mono", fat="bold", thick="bold", strong="bold",
    elegant="contrast", fashion="contrast", hindi="devanagari",
    marathi="devanagari", nepali="devanagari", punjabi="gurmukhi", urdu="arabic",
    persian="arabic", russian="cyrillic", kanji="japanese", hangul="korean",
    grotesque="sans", clean="sans", modern="sans", slab="slab", classic="serif",
)  # fmt: skip
NOISE = "a an the font fonts for with and in style type typeface some very".split()
# Families that many designers choose. Only used to order equal matches.
KNOWN = """Inter, Roboto, Montserrat, Poppins, Open Sans, Lato, Oswald, Bebas Neue, Anton,
Archivo Black, League Spartan, Barlow Condensed, Playfair Display, Merriweather, Lora,
Cormorant Garamond, DM Serif Display, Bodoni Moda, Abril Fatface, Roboto Slab, Zilla Slab,
Pacifico, Caveat, Dancing Script, Permanent Marker, Great Vibes, Satisfy, Lobster,
JetBrains Mono, Space Mono, IBM Plex Mono, Roboto Mono, Special Elite, Press Start 2P,
Raleway, Work Sans, DM Sans, Space Grotesk, Outfit, Manrope, Unbounded, Syne, Bangers,
Righteous, Orbitron, Creepster, Rye, Cinzel, Fjalla One, Teko, Rubik, Nunito, Mukta,
Hind, Noto Sans Devanagari, Noto Sans Arabic, Cairo, Heebo, Noto Sans JP, Noto Sans KR"""
COMMON = {*WEIGHTS, *SLANTS, *SCRIPTS, *ALIKE.values()}
KNOWN = [re.sub(r"\W", "", s).lower() for s in KNOWN.split(",")]

# Chosen by hand, because a mood cannot be measured from letter shapes.
MOODS = dict(
    horror="Creepster, Nosifer, Butcherman, Eater, Rubik Wet Paint",
    western="Rye, Sancreek, Ewert, Smokum",
    comic="Bangers, Luckiest Guy, Comic Neue, Chewy",
    retro="Monoton, Righteous, Limelight, Shrikhand, Bungee Shade",
    futuristic="Orbitron, Audiowide, Michroma, Exo 2, Syncopate",
    pixel="Press Start 2P, VT323, Silkscreen, Pixelify Sans",
    playful="Fredoka, Baloo 2, Chewy, Lilita One, Bubblegum Sans",
    stencil="Black Ops One, Saira Stencil One, Stardos Stencil, Allerta Stencil",
    medieval="UnifrakturMaguntia, MedievalSharp, Pirata One, New Rocker",
    luxury="Cinzel, Bodoni Moda, Playfair Display, Cormorant Garamond, Italiana",
    cinematic="Cinzel, Bebas Neue, Oswald, Anton, League Gothic",
    script="Caveat, Dancing Script, Pacifico, Permanent Marker, Great Vibes, Satisfy, Kalam",
    graffiti="Rock Salt, Permanent Marker, Rubik Spray Paint, Sedgwick Ave Display",
)
MOODS = {k: [re.sub(r"\W", "", n).lower() for n in v.split(",")] for k, v in MOODS.items()}

LOCK = threading.Lock()
SHELVES = {}
FOUND = {}  # Fonts found by their file name alone
LISTED = {}  # Font folders: when they were listed, and what was there


def plain(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def libraries(root):
    """Folders of fonts in order of preference, as (kind, folder)."""
    rows = [("workspace", root / "fonts")]
    if os.getenv("HC_FONTS"):
        rows.append(("library", Path(os.environ["HC_FONTS"])))
    else:
        for base in (Path(__file__).parents[1], Path(sys.executable).parent, root.parent):
            if (base / FOLDER).is_dir():
                rows.append(("library", base / FOLDER))
                break
    return rows + [("system", Path(s)) for s in SYSTEM]


def files(folder):
    try:
        for entry in sorted(os.scandir(folder), key=lambda e: e.name):
            if entry.is_dir():
                yield from files(entry.path)
            elif entry.name.lower().endswith(SUFFIXES):
                yield Path(entry.path), entry.stat()
    except OSError:
        return


def label(path):
    """A file name without the commas and brackets of variable fonts."""
    stem, n = re.subn(r"\[.*?\]", "-Variable", path.stem)
    return (stem if n else path.stem) + path.suffix


def styles(name):
    """Weight and slant named by words such as 'SemiBold Italic', and what is left."""
    rest, weight, slant = plain(name), None, False
    for word in SLANTS:
        if word in rest:
            rest, slant = rest.replace(word, "", 1), True
    for word in sorted(WEIGHTS, key=len, reverse=True):
        if word in rest:
            rest, weight = rest.replace(word, "", 1), WEIGHTS[word]
            break
    return weight, slant, rest


def head(path):
    """Family, style and weight range of one file. None when it cannot be read."""
    try:
        font = ImageFont.truetype(str(path), 20)
        family, style = font.getname()
    except (OSError, ValueError):
        return None
    if not family:
        return None
    try:
        axes = freetype.Face(str(path)).get_variation_info().axes
    except Exception:
        axes = []  # freetype-py raises its own error for fonts without axes
    weight, slant, rest = styles(style or "")
    return dict(
        family=family,
        weight=weight or 400,
        italic=slant,
        other=rest,
        axes={a.tag: [a.minimum, a.maximum] for a in axes},
    )


def mask(font, text):
    a = np.array(font.getmask(text, "L"), np.uint8)
    w, h = font.getmask(text, "L").size
    return a.reshape(h, w) if w and h else np.zeros((1, 1), np.uint8)


def look(path, weight):
    """Tags measured from the drawn letters, and the scripts a font covers."""
    face = freetype.Face(str(path))
    scripts = [k for k, ch in SCRIPTS.items() if face.get_char_index(ord(ch))]
    if "latin" not in scripts:
        return [], scripts
    font, tags = ImageFont.truetype(str(path), 100), []
    try:
        axes = face.get_variation_info().axes
        font.set_variation_by_axes([400 if a.tag == "wght" else a.default for a in axes])
    except Exception:
        pass  # Not a variable font
    I, o, n4 = (mask(font, s) > 110 for s in ("I", "o", "nnnn"))
    mono = abs(font.getlength("i") - font.getlength("m")) < 0.5
    cap = max(1, I.shape[0])
    width = font.getlength("HAMBURGnoesti") / 13 / cap
    joined = cv.connectedComponents(n4.astype(np.uint8))[0] == 2
    if mono:
        tags.append("mono")
    stem = I[cap // 4 : 3 * cap // 4]
    left = stem.argmax(axis=1) if stem.any(axis=1).all() else np.zeros(len(stem))
    drift = left - np.polyval(np.polyfit(np.arange(len(left)), left, 1), np.arange(len(left)))
    drawn = len(left) > 8 and drift.std() > 0.75  # No ruler makes this edge
    if joined or drawn:
        tags.append("script" if joined else "drawn")
    elif not mono:
        # A serif makes the ends of a capital I wider than its middle.
        rows = I.sum(axis=1)
        middle = np.median(rows[cap // 3 : max(cap // 3 + 1, 2 * cap // 3)])
        ends = min(rows[: max(1, cap // 12)].max(), rows[-max(1, cap // 12) :].max())
        tags.append("serif" if middle and ends > 1.5 * middle else "sans")
    if o.shape[0] > 8 and o.shape[1] > 8:
        solid = np.pad(o, 1).astype(np.uint8)
        across = solid[solid.shape[0] // 2]
        side = int(across[across.argmax() :].argmin())
        # The thinnest place is seldom exactly at the top.
        thin = min(
            (int(c[c.argmax() :].argmin()) for c in solid.T[len(solid.T) // 3 : -(len(solid.T) // 3)]),
            default=0,
        )
        if thin and side / thin > 2.8:
            tags.append("contrast")
    if width < 0.62:
        tags.append("condensed")
    if width > 1.05:
        tags.append("wide")
    ink = I.any(axis=0).sum() / cap if "sans" in tags else 0
    if weight >= 700 or ink > 0.24:
        tags.append("bold")
    if weight <= 300 or 0 < ink < 0.09:
        tags.append("light")
    return tags, scripts


def licence(path):
    face = freetype.Face(str(path))
    text = ""
    for i in range(face.sfnt_name_count):
        row = face.get_sfnt_name(i)
        if row.name_id in (13, 14):
            code = "utf-16-be" if row.platform_id in (0, 3) else "latin-1"
            text += " " + row.string.decode(code, "ignore").lower()
    for name, marks in (
        ("SIL Open Font License", ("open font", "openfont", "ofl")),
        ("Apache 2.0", ("apache",)),
        ("Ubuntu Font Licence", ("ubuntu",)),
    ):
        if any(m in text for m in marks):
            return name
    return "not stated in the file"


def build(rows):
    """Group files into families and describe one typical file of each."""
    out = {}
    for kind, path in rows:
        h = head(path)
        if h is None:
            continue
        key = plain(h["family"])
        if not key:
            continue
        fam = out.setdefault(key, dict(name=h["family"], source=kind, files=[]))
        # A project often holds one weight of a family. The others are still in the library.
        style = {k: h[k] for k in ("weight", "italic", "other", "axes")}
        if not any(all(f[k] == v for k, v in style.items()) for f in fam["files"]):
            fam["files"].append(style | dict(path=str(path), file=label(path)))
    for key, fam in list(out.items()):
        typical = min(
            fam["files"], key=lambda f: (f["italic"], len(f["other"]), abs(f["weight"] - 400))
        )
        try:
            fam["tags"], fam["scripts"] = look(typical["path"], typical["weight"])
            fam["licence"] = licence(typical["path"])
        except Exception:
            del out[key]  # An unreadable font must not stop the others
            continue
        name = fam["name"].lower()
        for word, tag in (("script", "script"), ("hand", "script"), ("slab", "slab")):
            if word in name.split() or (word == "slab" and word in name):
                fam["tags"] = [t for t in fam["tags"] if t != "sans"] + [tag]
        fam["tags"] = list(dict.fromkeys(fam["tags"]))
        weights = {f["weight"] for f in fam["files"]}
        for f in fam["files"]:
            lo, hi = f["axes"].get("wght", (0, 0))
            weights |= {w for w in range(100, 1000, 100) if lo <= w <= hi}
        fam["weights"] = sorted(weights)
        fam["italic"] = any(f["italic"] for f in fam["files"])
    return out


def shelf(root, fresh=False):
    """All known families by plain name. Described once, then read from the cache."""
    with LOCK:
        if not fresh and root in SHELVES:
            return SHELVES[root]
        rows, seal = [], hashlib.sha256(str(VERSION).encode())
        for kind, folder in libraries(root):
            for path, info in files(folder):
                rows.append((kind, path))
                seal.update(f"{path}|{info.st_size}|{info.st_mtime_ns}\n".encode())
        saved = root / "cache/fonts.json"
        try:
            data = json.loads(saved.read_text(encoding="utf8"))
            if data["seal"] != seal.hexdigest():
                raise ValueError
        except (OSError, ValueError, KeyError, TypeError):
            data = dict(seal=seal.hexdigest(), families=build(rows))
            tmp = saved.with_name("fonts-" + uuid.uuid4().hex + ".part")
            store.write(tmp, data)
            store.replace(tmp, saved)
        SHELVES[root] = data["families"]
        return SHELVES[root]


def listed(folder, keep=30):
    """The files of a font folder. Thousands of folders take a moment, so the list is kept for a short while."""
    now = time.monotonic()
    if folder not in LISTED or now - LISTED[folder][0] > keep:
        LISTED[folder] = now, [*files(folder)]
    return LISTED[folder][1]


def nearby(root, want):
    """Files whose own name or folder begins the wanted name."""
    for kind, folder in libraries(root):
        for path, _ in listed(folder) if kind == "library" else files(folder):
            names = plain(re.split(r"[-\[]", path.stem)[0]), plain(path.parent.name)
            if any(len(n) > 2 and want.startswith(n) for n in names):
                yield kind, path


def choose(shelves, want):
    """The best file for a plain name, its axes, and whether it is exactly what was asked."""
    for key in sorted((k for k in shelves if want.startswith(k)), key=len, reverse=True):
        weight, italic, rest = styles(want[len(key) :])
        named = [f for f in shelves[key]["files"] if rest == f["other"]]
        if rest and not named:
            continue
        goal = weight or 400

        def cost(f):
            lo, hi = f["axes"].get("wght", (f["weight"],) * 2)
            return (f["italic"] != italic, max(lo - goal, goal - hi, 0), bool(f["axes"]))

        f = min(named or shelves[key]["files"], key=cost)
        axes = {}
        if "wght" in f["axes"]:
            lo, hi = f["axes"]["wght"]
            axes = dict(wght=min(hi, max(lo, goal)))
        return f, axes, cost(f)[:2] == (False, 0) and bool(named)
    return None


def pick(root, name):
    """The best file for 'Family', 'Family Bold' or 'Family SemiBold Italic'."""
    want = plain(name)
    if root not in SHELVES and not (root / "cache/fonts.json").is_file():
        # Describing thousands of fonts takes a while. File names are often enough.
        got = FOUND.get((root, want))
        if not got or not Path(got[0]["path"]).is_file():
            got = choose(build(nearby(root, want)), want)
        if got and got[2]:
            FOUND[root, want] = got
            return got[:2]
    for fresh in (False, True):  # A font may have been added since the last look
        shelves = shelf(root, fresh)
        got = choose(shelves, want)
        if got:
            return got[:2]
    near = difflib.get_close_matches(want, shelves, 3, 0.6)
    names = ", ".join(shelves[k]["name"] for k in near)
    raise ValueError(
        f"No font is called '{name}'."
        + (f" Did you mean {names}?" if names else ' Try FONTS "bold condensed"')
    )


def handy(root, names, text=""):
    """The first of these fonts that is found by its file name at once and can draw the text.

    None when there is none. Describing all fonts of a computer can take a minute, and this never does."""
    from fontTools.ttLib import TTFont

    for name in names:
        want = plain(name)
        got = FOUND.get((root, want)) or choose(build(nearby(root, want)), want)
        if not got or not got[2] or not Path(got[0]["path"]).is_file():
            continue
        try:
            drawn = TTFont(got[0]["path"], lazy=True, fontNumber=0).getBestCmap()
        except Exception:
            continue
        if all(ord(ch) in drawn for ch in text if not ch.isspace()):
            FOUND[root, want] = got
            return name
    return None


def locate(root, file):
    """Path of a font file that is only in the library, by its stored name."""
    for kind, folder in libraries(root):
        if kind != "library":
            continue
        if folder not in SHELVES:
            SHELVES[folder] = {label(p).lower(): p for p, _ in reversed([*files(folder)])}
        return SHELVES[folder].get(file.lower())
    return None


def settle(root, node, own_axes=False):
    """Replace a font name by a file name, with the axes that give its weight."""
    font = node.get("font")
    if isinstance(font, str) and font and not font.lower().endswith(SUFFIXES):
        f, axes = pick(root, font)
        node["font"] = f["file"]
        if own_axes:
            axes = {**axes, **node.get("axes", {})}
        node.pop("axes", None)
        if axes:
            node["axes"] = axes
    names = node.get("fallback")
    if isinstance(names, str) and names:
        node["fallback"] = ",".join(
            n if n.lower().endswith(SUFFIXES) else pick(root, n)[0]["file"]
            for n in (s.strip() for s in names.split(","))
            if n
        )


def text_nodes(p, only=None):
    """Every place in a project, or in the given clips and scenes, that can name a font."""
    for k, c in p["clips"].items():
        if only is None or k in only:
            yield c
            if isinstance(c.get("params"), dict):
                yield c["params"]
            if "sequence" in c:
                yield from text_nodes(c["sequence"])

    def walk(rows):
        for row in rows:
            yield row
            yield from walk(row.get("children", []))

    for k, doc in p.get("scenes", {}).items():
        if only is None or k in only:
            yield from walk(doc.get("layers", []))


def borrowed(root, p):
    """Library files that this project uses and does not hold yet, by stored name."""
    out = {}
    for node in text_nodes(p):
        for name in [node.get("font"), *str(node.get("fallback") or "").split(",")]:
            if isinstance(name, str) and name and not (root / "fonts" / Path(name).name).is_file():
                path = locate(root, Path(name).name)
                if path:
                    out[Path(name).name] = path
    return out


def sample(root, file, axes, text, size=72):
    """A small picture of some words, shaped exactly as the renderer does it."""
    from .type import typography_tile

    c = dict(text=text, font=file, size=size, span=1, wrap=4000, padding=0)
    if axes:
        c["axes"] = axes
    a = typography_tile(root, c, 0, 4000, 400).img
    ys, xs = np.nonzero(a[:, :, 3] > 8)
    if not len(ys):
        raise ValueError(f"{file} cannot draw these words")
    a = a[ys.min() : ys.max() + 1, xs.min() : min(xs.max() + 1, xs.min() + 1400)]
    alpha = a[:, :, 3:].astype(np.float32) / 255
    ink = np.array([28, 23, 20], np.float32) * (1 - alpha) + 255 * alpha
    ink = cv.copyMakeBorder(
        ink.astype(np.uint8), 14, 14, 16, 16, cv.BORDER_CONSTANT, value=(28, 23, 20)
    )
    return cv.imencode(".png", ink)[1].tobytes()


def search(root, words="", text="", limit=12, thumbs=False):
    """Families that fit a description such as 'bold condensed' or 'hindi serif'."""
    if not 1 <= limit <= 60:
        raise ValueError("--limit is 1..60")
    shelves = shelf(root, fresh=True)
    asked = [w for w in re.findall(r"\w+", words.lower()) if w not in NOISE]
    asked = [ALIKE.get(w, w) for w in asked]
    codes = {script(ch).replace("Kana", "Hira") for ch in text}
    need = {k for k, ch in SCRIPTS.items() if script(ch) in codes}
    rows = []
    for key, fam in shelves.items():
        parts = set(re.findall(r"[a-z0-9]+", fam["name"].lower())) | {key}
        facts = {*fam["tags"], *fam["scripts"]}
        facts |= {mood for mood, names in MOODS.items() if key in names}
        if "drawn" in facts and not any(key in names for names in MOODS.values()):
            facts.add("script")  # Asking for handwriting should find both kinds
        if fam["italic"]:
            facts.add("italic")
        if fam["weights"][-1] >= 700:
            facts.add("bold")
        if fam["weights"][0] <= 300:
            facts.add("light")
        met = [w for w in asked if w in facts or w in parts or (len(w) > 3 and w in key)]
        if (asked and not met) or not need <= set(fam["scripts"]):
            continue
        named = sum(w in parts and w not in COMMON for w in asked)
        named += 2 * (plain(words) == key)
        chosen = [names.index(key) for m, names in MOODS.items() if m in asked and key in names]
        fame = min([KNOWN.index(key) if key in KNOWN else len(KNOWN), *chosen])
        rows.append((-len(met), -named, fame, len(fam["name"]), fam["name"], key, met))
    rows.sort()
    whole = [r for r in rows if len(r[6]) == len(asked)]
    out = []
    for *_, key, met in (whole or rows)[:limit]:
        fam = shelves[key]
        row = {k: fam[k] for k in "name tags weights italic scripts source licence".split()}
        if len(met) < len(asked):
            row["unmet"] = [w for w in asked if w not in met]
        row["use"] = f'FONT "{fam["name"]}"'
        if thumbs:
            heavy = "bold" in asked and fam["weights"][-1] >= 700
            f, axes = pick(root, fam["name"] + (" Bold" if heavy else ""))
            shown = text or fam["name"]
            if not text and "latin" not in fam["scripts"] and fam["scripts"]:
                shown = SCRIPTS[fam["scripts"][0]] * 4
            try:
                image = sample(root, f["file"], axes, shown[:60])
            except ValueError:
                continue
            row["picture"] = "data:image/png;base64," + base64.b64encode(image).decode()
        out.append(row)
    return dict(
        families=len(shelves),
        matches=len(whole),
        results=out,
        note="" if whole else "No family fits every word. unmet lists what is missing",
        limits="Tags are measured from the letter shapes. Look at a picture before choosing",
    )
