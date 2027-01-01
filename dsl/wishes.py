"""What a person wants, taken from one plain sentence by fixed rules. No language model is involved.

    30 seconds, calm, for a reel, title "Our summer", no captions

It says what it understood and which words it could not use, so that nobody has to guess."""

import re

FORMATS = {  # Words, and the format of SOCIAL that they mean
    "short": r"(youtube|yt) shorts?|shorts",
    "reel": r"(instagram |insta )?(reels?|stor(y|ies))|instagram|insta",
    "tiktok": r"tik ?tok",
    "square": r"square|1 ?: ?1",
    "landscape": r"landscape|widescreen|16 ?: ?9|(for )?youtube|horizontal",
}
SHAPES = {"1080x1920": r"9 ?: ?16|upright|portrait|vertical", "1080x1350": r"4 ?: ?5"}
PACES = {
    "calm": r"calm(er|ly)?|slow(er|ly)?|gentle|quiet(er)?|relax(ed|ing)|dreamy|peaceful|soft(er)?|elegant|romantic|emotional|sad",
    "fast": r"fast(er)?|quick(er|ly)?|energetic|lively|livelier|exciting|action|party|dynamic|punchy|hype|snappy|funny|fun|sporty",
}
LOOKS = {  # Ready-made effects over the whole film
    "noir": r"black[ -]and[ -]white|b ?& ?w|monochrome|noir",
    "warm": r"warm(er)?( colou?rs| look)?",
    "cool": r"(cool|cold)(er)? (colou?rs|look|tones?)",
    "cinematic": r"cinematic|like (a |in the )?(movies?|cinema)",
    "vintage": r"vintage|retro|nostalgic",
    "old-film": r"old film|silent film",
    "vivid": r"vivid|colou?rful|bright colou?rs",
}
SAID = {
    "short": "for YouTube Shorts", "reel": "for a reel", "tiktok": "for TikTok", "1080x1920": "upright", "1080x1350": "the shape 4:5", "noir": "black and white",
    "warm": "warm colours", "cool": "cool colours", "cinematic": "a cinema look", "vintage": "a vintage look", "old-film": "the look of an old film", "vivid": "strong colours",
}  # fmt: skip
SWITCHES = [  # (name, value, words)
    ("captions", False, r"(no|without|skip|remove)( the| any)? (captions?|subtitles?)"),
    ("captions", True, r"(with )?(captions?|subtitles?|subtitled|captioned)"),
    ("music", False, r"(no|without|skip|remove)( the| any)? (music|songs?)"),
    ("titles", False, r"(no|without|skip|remove)( the| any)? (titles?|text|words)"),
    ("effects", False, r"(no|without|skip)( the| any)? effects?"),
    ("effects", "more", r"(more|many|lots of|a lot of|plenty of|strong|crazy|wild)( more| of)? effects|full of effects|effects everywhere"),
    ("effects", True, r"(with )?(some |a few )?effects( on the beat)?"),
    ("joins", "cut", r"(no|without)( any)? transitions?|(hard|only|just) cuts( only)?|cuts only"),
    ("joins", "dissolve", r"dissolves?|cross-?fades?|smooth transitions|(soft|gentle) transitions"),
    ("sound", True, r"(keep|with)( the)?( original| real| natural)+ (sounds?|audio|noise)|original sound|real sound|natural sound"),
    ("sound", False, r"(no|without|mute)( the)?( original| real| natural| own)* (sounds?|audio|noise)|music only|only music"),
    ("talk", False, r"(no|without|skip)( the| any)? (talking|speech|voices?|dialogue)|montage|music video"),
    ("talk", True, r"(keep|with|use)( all)?( the)? (talking|speech|voices?|dialogue|interview)|interview|vlog"),
]
# Plays with time and effects that a wish can name. Words that could also describe what is seen, such as
# rain or stars, count only together with the word effect, or after with, add and plus.
NAMED = {
    "rewind": r"rewinds?|(revers(e|es|ed|ing)|back|backwards?)( the)?( video| clip| film| shot)?s?[ -]?(and)?( then)?( goes| go| runs| run| jumps| jump)?( to)?( the)?[ -]?(front|forwards?|ahead)( again)?",
    "reverse": r"reversed?|(play(s|ed)?( it| them)?|runs?) backwards?", "boomerang": r"boomerangs?", "stutter": r"stutters?", "scratch": r"scratch(es)?", "freeze": r"freeze[ -]?frames?|freezes",
    "velocity": r"velocity( edit)?|speed ramps?|speed (on|with) the beat", "stop-motion": r"stop[ -]motion", "slow-hit": r"slow[ -]?motion|slow[ -]?mo",
    "cutout": r"cut[ -]?out( the)? (people|persons?|subjects?|photos?|pictures?|images?)|cut[ -]?outs?|stickers?|pop[ -]?outs?",
    "glitch-hit": r"glitch(es|y)?", "flash": r"flash(es)?", "shake-hit": r"shak(e|es|ing|y)", "punch": r"zoom(s| in)? on the beat|punch(es)?|beat zooms?", "rgb-hit": r"rgb( split)?|split colou?rs",
    "light-trail": r"light trails?", "echo": r"echo(es)?|ghost(ing|s)?|trails?", "vhs-tape": r"vhs", "bokeh": r"bokeh", "lens-flare": r"lens flares?", "light-leak": r"light leaks?",
    "kaleidoscope": r"kaleidoscope", "hologram": r"hologram", "strobe": r"strobe", "film-grain": r"film grain|grain(y)?", "vignette": r"vignette", "portrait": r"blur(red)? background|background blur", "colour-pop": r"colou?r pop",
}  # fmt: skip
# Effects inside or behind an exact cut-out, by the words for them
INSIDE = {
    "veins": r"(blood[ -]?)?veins?|bloodshot|red lines", "flames": r"(on )?fire|(in )?flames?|flaming|burning|burns?", "lightning": r"(red |blue )?lightning|electric(ity)?", "laser": r"lasers?( beams?)?", "galaxy": r"galax(y|ies)|outer space|stars",
    "ice": r"ice|icy|frozen|freezing", "lava": r"lava|magma", "black-smoke": r"(black )?smok(e|y|ing)", "sparks": r"sparks?|sparkl(e|es|ing)", "neon-line": r"(glowing |neon )?out ?lines?|neon( lines?| outline)?|contour|aura",
    "outline-waves": r"waves around|pulsing out ?line", "dust-away": r"(turns? |dissolves? |crumbles? )?(in)?to dust|dust", "shining": r"glow(s|ing)?|shin(e|es|ing|y)|(full of )?light", "wavy": r"wav(y|es?|ing)",
    "darkness": r"(pitch[ -])?black(ness)?|dark(ness|er)?|demon(ic)?|evil|shadows?",
}  # fmt: skip
COLOURS = dict(red="#ff2a1a", blue="#2a7bff", green="#2fe060", purple="#a03cff", pink="#ff5ac8", yellow="#ffd83c", orange="#ff7a1e", white="#ffffff", gold="#ffc23c", cyan="#36e0ff", violet="#8a4dff")
THE = r"(?: the| his| her| their| my| your| a| an| all)?"
PERSON = r"(?:person|people|man|woman|boy|girl|guy|actor|dancer|player|singer|hero|body|subject|him|her|them|me)"
PLACES = [  # (what is cut out, outside of it, words for the place)
    ("whites", False, rf"whites?(?: part| colou?r)? of{THE} eyes?|eye ?whites?(?: part| colou?r)?|whites|eyes?"),
    ("person", True, rf"backgrounds?|surroundings|behind{THE} {PERSON}|everything (?:else|behind(?:{THE} {PERSON})?)"),
    ("person", False, PERSON),
]
ENDS = r"(?=\s*(?:$|[,.;:!?&]|and |plus |with |then |while |when |in |on |at |for |during ))"  # Not "in a dark room"
SPARE = set(
    """a an the of for with and or in on to my our me us it is be should that this please make film video clip movie edit
    look looks looking feel feels want would like i we you nice good great beautiful cool some about at least most more
    very really bit little titled title titles called name named text saying says end ending words long length sec put use it's
    style mood pace all everything them then its so just only create cut together add beat beats effect effects plus""".split()
)
NUMBER = r"(\d+(?:[.,]\d+)?)"
QUOTES = r"(?P<q>[\"“”„])(?P<x>[^\"“”„]{1,120})[\"“”]|(?<!\w)'(?P<y>[^']{1,120})'(?!\w)"


def seconds(text):
    """(length in seconds or None, the text without it)"""
    for pattern, value in (
        (r"\b(\d{1,2}):([0-5]\d)\b(?!\s*:)", lambda m: 60 * int(m[1]) + int(m[2])),
        (NUMBER + r"\s*-?\s*(minutes?|mins?|m)\s*(?:and\s*)?" + NUMBER + r"\s*-?\s*(seconds?|secs?|s)\b", lambda m: 60 * num(m[1]) + num(m[3])),
        (NUMBER + r"\s*-?\s*(minutes?|mins?)\b", lambda m: 60 * num(m[1])),
        (NUMBER + r"\s*-?\s*(seconds?|secs?|s)\b", lambda m: num(m[1])),
        (r"\bhalf a minute\b", lambda m: 30.0),
        (r"\b(a|one) minute\b", lambda m: 60.0),
    ):
        m = re.search(pattern, text)
        if m:
            return value(m), text[: m.start()] + " " + text[m.end() :]
    return None, text


def num(x):
    return float(x.replace(",", "."))


def read(text, now=None):
    """The wish as {length, format, size, pace, look, titles, words, captions, music, sound, talk, joins, ...}.

    now is the length of the film as it is, for shorter and longer."""
    out, said, left = dict(titles=None, words=[]), [], " " + str(text or "") + " "
    for m in list(re.finditer(QUOTES, left)):
        x = " ".join((m["x"] or m["y"]).split())
        if x:
            out["words"].append(x)
    left = re.sub(QUOTES, " ", left).lower().replace("’", "'")
    if out["words"]:
        said.append("the words " + " and ".join(f"“{x}”" for x in out["words"]))

    def take(pattern):
        nonlocal left
        found = rf"(?<![\w-])(?:{pattern})(?![\w-])"
        hit = re.search(found, left)
        left = re.sub(found, " ", left) if hit else left
        return bool(hit)

    def choose(*tables):
        for table, name in tables:
            for k, pattern in table.items():
                if out.get(name) is None and take(pattern):
                    out[name] = k
                    said.append(SAID.get(k, k))

    choose((FORMATS, "format"), (SHAPES, "size"))  # Before the length, because 9:16 is not a time
    out["length"], left = seconds(left)
    if out["length"] is None and take("short"):
        out["length"] = 15.0
    if out["length"] is not None:
        out["length"] = round(min(1800.0, max(3.0, out["length"])), 3)
        said.append(f"{out['length']:g} seconds")
    for word, k in (("shorter", 0.7), ("longer", 1.4)):
        if re.search(rf"\b{word}\b", left):
            left = re.sub(rf"\b(a (bit|little) |much )?{word}\b", " ", left)
            if now and out["length"] is None:
                out["length"] = round(max(3.0, now * k), 1)
                said.append(f"{word}, so {out['length']:g} seconds")

    for name, value, pattern in SWITCHES:
        if take(pattern) and name not in {k for k, v in out.items() if v not in (None, [])}:
            out[name] = value
            said.append({
                ("captions", False): "no captions", ("captions", True): "captions", ("music", False): "no music", ("titles", False): "no titles",
                ("joins", "cut"): "cuts only", ("joins", "dissolve"): "dissolves", ("sound", True): "the original sound stays",
                ("sound", False): "no original sound", ("talk", False): "no speech", ("talk", True): "speech leads",
                ("effects", False): "no effects", ("effects", "more"): "more effects", ("effects", True): "effects",
            }[name, value])  # fmt: skip
    cuts, left = [], " " + " ".join(left.split()) + " "
    if take(rf"(?:{THE.replace('?:', '')} )?(?:titles?|text|words?|name) (?:is |are |stands? |goes |appears? )?(?:behind|in back of){THE} {PERSON}|{PERSON} (?:stands? |walks? |is )?(?:in front of|before){THE} (?:titles?|text|words?|name)"):
        out["behind"] = True
        said.append("the title behind the person")
    if out.get("effects") is not False:
        for what, outside, place in PLACES:
            for name, pattern in INSIDE.items():
                hues = "|".join(COLOURS)
                ink, after = rf"(?:(?P<ink>{hues}) )?", rf"(?: (?:in )?(?P<ink2>{hues}))?"
                link = r"(?: (?:effects?|vfx))?(?: (?:in|inside|into|on|onto|for|of|from|at|around|over|to|with|and|make|makes|turns?|the|goes?|gets?|is|are|be|becomes?))*"
                for order in (rf"{ink}(?:{pattern}){link}{THE} (?:{place}){after}", rf"(?:{place}){link}{THE} {ink}(?:{pattern}){after}{ENDS}"):
                    m = re.search(rf"(?<![\w-])(?:{order})(?![\w-])", left)
                    if m and len(cuts) < 4:
                        rest, names = left[m.end() :], [name]
                        while next_ := re.match(rf"\s*(?:,|and|plus|&) (?:{'|'.join(f'(?P<x{i}>{x})' for i, x in enumerate(INSIDE.values()))}){ENDS}", rest):
                            names.append([*INSIDE][next(int(k[1:]) for k, v in next_.groupdict().items() if v and k[0] == "x")])
                            rest = rest[next_.end() :]
                        left, hue = left[: m.start()] + " " + rest, m["ink"] or m["ink2"]
                        for n in sorted(dict.fromkeys(names), key=lambda n: n != "darkness")[: 4 - len(cuts)]:  # Flames burn on the black, not under it
                            row = dict(what=what, fx=n, **({"out": True} if outside else {}))
                            if hue and n == name and not (n == "veins" and hue == "red"):
                                row["color"] = COLOURS[hue]
                            cuts.append(row)
                            said.append(f"{n.replace('-', ' ')} {'behind the person' if outside else 'in the eyes' if what == 'whites' else 'on the person'}")
        for ink, code in COLOURS.items():
            if len(cuts) < 4 and take(rf"(?:with |make |makes |turns? |give )?{THE} ?{ink}(?: colou?red)? eyes?|eyes? (?:to |into |in |are |is |turns? |become |colou?red )*{ink}"):
                cuts.append(dict(what="irises", fx="recolour", color=code))
                said.append(f"{ink} eyes")
    if cuts:
        out["cuts"] = cuts
    named = []
    for name, pattern in NAMED.items():
        if out.get("effects") is not False and take(rf"(?:with |add |plus |a |an |the |some )*(?:{pattern})(?: effects?)?"):
            named.append(name)
    from engine import fx

    for name in sorted(fx.ALL, key=len, reverse=True):
        said_ = re.escape(name.replace("-", " ")).replace(r"\ ", "[ -]")
        if out.get("effects") is not False and name not in named and name not in LOOKS and take(rf"(?:with|add|plus)(?: some| a| an| the)? {said_}(?: effects?)?|(?:the |a |some )?{said_} effects?"):
            named.append(name)
    if named:
        out["named"] = named[:6]
        said.append(("the effect " if len(named) == 1 else "the effects ") + ", ".join("cut-outs" if n == "cutout" else n.replace("-", " ") for n in named[:6]))
    choose((PACES, "pace"), (LOOKS, "look"))
    rest = [w for w in re.findall(r"[^\W_][\w'-]*", left) if w not in SPARE]
    out.update(understood=said, unclear=list(dict.fromkeys(rest))[:12])
    return {k: v for k, v in out.items() if v is not None}


def about(w):
    """The words that no rule understands, as something that could be seen in a picture."""
    return " ".join(x for x in w.get("unclear", []) if len(x) > 2 and not x.isdigit())


def spoken(w, seeing=False):
    """One sentence about what was understood. seeing: the model that compares words with pictures is there."""
    said = w["understood"]
    text = "Understood: " + ", ".join(said) + "." if said else "No wishes, so the usual."
    if seeing and about(w):
        text += f" Shots that look like “{about(w)}” are preferred."
    elif w["unclear"]:
        text += " Not used: " + ", ".join(w["unclear"]) + "."
    return text
