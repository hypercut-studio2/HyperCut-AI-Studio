"""A labelled picture-search set. Answers were written before any model was scored.

Drawings are made here. Film moments are used only when the films are present, because
they belong to the owner and are not distributed. This is animation and illustration,
not camera footage, so results do not describe real recordings.
"""

import json
from pathlib import Path
import cv2 as cv
import numpy as np

BASE = Path(__file__).resolve().parents[2]
W, H = 480, 270


def canvas(color):
    return np.full((H, W, 3), color, np.uint8)


def poly(im, pts, color):
    cv.fillPoly(im, [np.int32(pts)], color, cv.LINE_AA)


def dot(im, x, y, r, color, w=-1):
    cv.circle(im, (int(x), int(y)), int(r), color, w, cv.LINE_AA)


def box(im, a, b, color, w=-1):
    cv.rectangle(im, a, b, color, w, cv.LINE_AA)


def house():
    im = canvas((150, 205, 240))
    box(im, (0, 200), (W, H), (90, 170, 80))
    box(im, (160, 120), (320, 220), (235, 215, 180))
    poly(im, [(140, 120), (240, 50), (340, 120)], (170, 60, 50))
    box(im, (220, 160), (260, 220), (110, 70, 40))
    box(im, (175, 140), (205, 170), (130, 190, 230))
    box(im, (275, 140), (305, 170), (130, 190, 230))
    return im


def tree():
    im = canvas((170, 215, 245))
    box(im, (0, 215), (W, H), (100, 175, 80))
    box(im, (225, 140), (255, 225), (110, 75, 45))
    for x, y in ((240, 90), (200, 115), (280, 115), (220, 70), (262, 72)):
        dot(im, x, y, 45, (45, 130, 55))
    return im


def car():
    im = canvas((205, 215, 225))
    box(im, (0, 195), (W, H), (90, 90, 95))
    box(im, (110, 130), (370, 190), (210, 35, 35))
    poly(im, [(160, 130), (195, 85), (290, 85), (330, 130)], (210, 35, 35))
    poly(im, [(175, 128), (202, 94), (238, 94), (238, 128)], (180, 220, 240))
    poly(im, [(246, 128), (246, 94), (284, 94), (313, 128)], (180, 220, 240))
    for x in (170, 310):
        dot(im, x, 192, 27, (25, 25, 25))
        dot(im, x, 192, 12, (180, 180, 180))
    return im


def fish():
    im = canvas((30, 110, 180))
    cv.ellipse(im, (230, 135), (85, 45), 0, 0, 360, (250, 150, 40), -1, cv.LINE_AA)
    poly(im, [(305, 135), (370, 90), (370, 180)], (250, 150, 40))
    dot(im, 180, 125, 9, (255, 255, 255))
    dot(im, 178, 125, 4, (0, 0, 0))
    for x, y, r in ((110, 90, 9), (95, 60, 6), (120, 40, 5)):
        dot(im, x, y, r, (200, 230, 250), 2)
    return im


def snowman():
    im = canvas((120, 170, 215))
    box(im, (0, 220), (W, H), (245, 248, 252))
    dot(im, 240, 195, 48, (250, 250, 252))
    dot(im, 240, 125, 36, (250, 250, 252))
    dot(im, 240, 72, 26, (250, 250, 252))
    box(im, (215, 22), (265, 50), (30, 30, 35))
    box(im, (203, 48), (277, 54), (30, 30, 35))
    dot(im, 231, 67, 3, (0, 0, 0))
    dot(im, 249, 67, 3, (0, 0, 0))
    poly(im, [(240, 74), (272, 80), (240, 82)], (240, 130, 30))
    for y in (112, 128, 144):
        dot(im, 240, y, 4, (0, 0, 0))
    rng = np.random.default_rng(1)
    for x, y in rng.integers(0, (W, H), (60, 2)):
        dot(im, x, y, 2, (255, 255, 255))
    return im


def sailboat():
    im = canvas((165, 215, 245))
    box(im, (0, 175), (W, H), (35, 100, 170))
    poly(im, [(150, 170), (330, 170), (295, 210), (185, 210)], (130, 75, 40))
    cv.line(im, (240, 45), (240, 170), (90, 60, 40), 5)
    poly(im, [(247, 50), (247, 160), (325, 160)], (255, 255, 255))
    poly(im, [(233, 65), (233, 160), (170, 160)], (245, 245, 250))
    return im


def cat():
    im = canvas((245, 225, 200))
    dot(im, 240, 145, 75, (90, 90, 95))
    poly(im, [(172, 115), (180, 40), (225, 80)], (90, 90, 95))
    poly(im, [(308, 115), (300, 40), (255, 80)], (90, 90, 95))
    for x in (212, 268):
        cv.ellipse(im, (x, 130), (14, 17), 0, 0, 360, (190, 220, 90), -1, cv.LINE_AA)
        cv.ellipse(im, (x, 130), (4, 14), 0, 0, 360, (0, 0, 0), -1, cv.LINE_AA)
    poly(im, [(231, 155), (249, 155), (240, 166)], (240, 150, 160))
    for s in (-1, 1):
        for d in (-8, 2, 12):
            cv.line(
                im,
                (240 + s * 20, 165),
                (240 + s * 95, 160 + d * 2),
                (40, 40, 40),
                2,
                cv.LINE_AA,
            )
    return im


def flower():
    im = canvas((200, 230, 200))
    cv.line(im, (240, 135), (240, 262), (50, 130, 50), 8)
    for a in np.arange(0, 6.28, 0.785):
        dot(im, 240 + 44 * np.cos(a), 100 + 44 * np.sin(a), 25, (235, 90, 150))
    dot(im, 240, 100, 26, (250, 205, 50))
    return im


def traffic():
    im = canvas((160, 200, 225))
    box(im, (232, 200), (248, H), (70, 70, 70))
    box(im, (200, 30), (280, 205), (40, 42, 45))
    dot(im, 240, 62, 23, (240, 40, 40))
    dot(im, 240, 117, 23, (90, 80, 30))
    dot(im, 240, 172, 23, (25, 80, 40))
    return im


def umbrella():
    im = canvas((120, 135, 155))
    cv.ellipse(im, (240, 130), (105, 85), 0, 180, 360, (120, 50, 160), -1, cv.LINE_AA)
    cv.line(im, (240, 125), (240, 215), (40, 40, 40), 5)
    cv.ellipse(im, (225, 215), (15, 15), 0, 0, 180, (40, 40, 40), 5, cv.LINE_AA)
    for x, y in np.random.default_rng(2).integers(0, (W, H), (90, 2)):
        cv.line(
            im,
            (int(x), int(y)),
            (int(x) - 4, int(y) + 14),
            (190, 210, 235),
            1,
            cv.LINE_AA,
        )
    return im


def clock():
    im = canvas((235, 225, 210))
    dot(im, 240, 135, 100, (50, 50, 60))
    dot(im, 240, 135, 90, (252, 252, 252))
    for k in range(12):
        a = k * np.pi / 6
        cv.putText(
            im,
            str(k or 12),
            (int(240 + 74 * np.sin(a)) - 9, int(135 - 74 * np.cos(a)) + 7),
            0,
            0.6,
            (20, 20, 20),
            2,
            cv.LINE_AA,
        )
    cv.line(im, (240, 135), (240, 80), (20, 20, 20), 5, cv.LINE_AA)
    cv.line(im, (240, 135), (280, 155), (20, 20, 20), 7, cv.LINE_AA)
    return im


def pizza():
    im = canvas((95, 65, 45))
    dot(im, 240, 135, 112, (205, 145, 75))
    dot(im, 240, 135, 98, (250, 205, 95))
    for x, y in ((200, 95), (275, 90), (240, 140), (185, 165), (290, 165), (245, 200)):
        dot(im, x, y, 17, (190, 45, 35))
    for x, y in ((225, 65), (165, 125), (310, 120), (215, 190)):
        dot(im, x, y, 6, (50, 110, 45))
    return im


def night():
    im = canvas((12, 16, 45))
    dot(im, 350, 70, 38, (245, 240, 205))
    dot(im, 335, 62, 34, (12, 16, 45))
    for x, y in np.random.default_rng(3).integers(0, (W, H), (110, 2)):
        dot(im, x, y, 1.5, (255, 255, 240))
    poly(im, [(0, H), (90, 190), (190, 240), (300, 180), (W, 235), (W, H)], (5, 7, 18))
    return im


def chart():
    im = canvas((250, 250, 250))
    cv.line(im, (70, 230), (430, 230), (40, 40, 40), 3)
    cv.line(im, (70, 230), (70, 40), (40, 40, 40), 3)
    for i, h in enumerate((50, 85, 70, 125, 160)):
        box(im, (100 + i * 65, 230 - h), (140 + i * 65, 228), (50, 110, 200))
    return im


# name: drawing, question, the same idea in other languages
DRAWN = {
    "house": (house, "a house with a red roof", ["ein Haus", "एक घर"]),
    "tree": (tree, "a green tree", ["un árbol", "一棵树"]),
    "car": (car, "a red car", ["une voiture rouge", "लाल गाड़ी"]),
    "fish": (fish, "an orange fish under water", ["un pez", "魚"]),
    "snowman": (snowman, "a snowman in winter", ["ein Schneemann", "雪だるま"]),
    "sailboat": (sailboat, "a boat on the sea", ["un barco", "नाव"]),
    "cat": (cat, "the face of a cat", ["eine Katze", "बिल्ली"]),
    "flower": (flower, "a pink flower", ["una flor", "फूल"]),
    "traffic": (traffic, "a traffic light showing red", ["eine Ampel", "信号機"]),
    "umbrella": (umbrella, "rainy weather with an umbrella", ["un parapluie", "छाता"]),
    "clock": (clock, "what time is it, a clock", ["un reloj", "घड़ी"]),
    "pizza": (pizza, "something to eat, italian food", ["eine Pizza", "पिज़्ज़ा"]),
    "night": (night, "the moon and stars at night", ["la luna", "चाँद और तारे"]),
    "chart": (
        chart,
        "a bar chart with rising numbers",
        ["ein Balkendiagramm", "棒グラフ"],
    ),
}
FILMS = [  # file, second, name, question, other languages
    (
        "build/people.png",
        0,
        "basketball",
        "people playing basketball",
        ["बास्केटबॉल", "jugadores de baloncesto"],
    ),
]
# Moments from your own films: the same five values per row. The file is never shared.
OWN = Path(__file__).with_name("films.local.json")
if OWN.is_file():
    FILMS += map(tuple, json.loads(OWN.read_text(encoding="utf8")))


def pictures():
    """(name, RGB picture, question, translations). Missing films are left out."""
    out = [(k, f(), q, more) for k, (f, q, more) in DRAWN.items()]
    for file, t, name, q, more in FILMS:
        path = BASE / file
        if not path.is_file():
            continue
        if path.suffix == ".png":
            im = cv.imread(str(path))
        else:
            v = cv.VideoCapture(str(path))
            v.set(cv.CAP_PROP_POS_MSEC, t * 1000)
            ok, im = v.read()
            v.release()
            if not ok:
                continue
        im = cv.resize(im, (W, H), interpolation=cv.INTER_AREA)
        out.append((name, cv.cvtColor(im, cv.COLOR_BGR2RGB), q, more))
    return out
