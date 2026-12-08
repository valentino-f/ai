"""Піксельний HUD-рендерер у стилі бортового комп'ютера.

Увесь інтерфейс малюється в один растровий кадр (Pillow) власним
бітовим шрифтом 5×7 — без залежності від системних шрифтів.
Вікно (tkinter) лише показує кадр і передає події миші/клавіатури,
тому цей модуль легко підключити й до іншої бібліотеки (pygame, Qt).
"""
from __future__ import annotations

import math
import random

import numpy as np
from PIL import Image, ImageDraw

W, H = 1600, 900            # логічний розмір кадру (16:9)

BG = (0, 0, 0)
FG = (236, 236, 236)
DIM = (136, 136, 136)
FAINT = (66, 66, 66)
GRID = (22, 22, 22)
RING = (44, 44, 44)

# ───────────────────────── шрифт 5×7 ─────────────────────────
_FONT_SRC = """
A
.###.
#...#
#...#
#####
#...#
#...#
#...#

B
####.
#...#
#...#
####.
#...#
#...#
####.

C
.###.
#...#
#....
#....
#....
#...#
.###.

D
####.
#...#
#...#
#...#
#...#
#...#
####.

E
#####
#....
#....
####.
#....
#....
#####

F
#####
#....
#....
####.
#....
#....
#....

G
.###.
#...#
#....
#.###
#...#
#...#
.####

H
#...#
#...#
#...#
#####
#...#
#...#
#...#

I
.###.
..#..
..#..
..#..
..#..
..#..
.###.

J
..###
...#.
...#.
...#.
...#.
#..#.
.##..

K
#...#
#..#.
#.#..
##...
#.#..
#..#.
#...#

L
#....
#....
#....
#....
#....
#....
#####

M
#...#
##.##
#.#.#
#.#.#
#...#
#...#
#...#

N
#...#
##..#
#.#.#
#.#.#
#..##
#...#
#...#

O
.###.
#...#
#...#
#...#
#...#
#...#
.###.

P
####.
#...#
#...#
####.
#....
#....
#....

Q
.###.
#...#
#...#
#...#
#.#.#
#..#.
.##.#

R
####.
#...#
#...#
####.
#.#..
#..#.
#...#

S
.####
#....
#....
.###.
....#
....#
####.

T
#####
..#..
..#..
..#..
..#..
..#..
..#..

U
#...#
#...#
#...#
#...#
#...#
#...#
.###.

V
#...#
#...#
#...#
#...#
#...#
.#.#.
..#..

W
#...#
#...#
#...#
#.#.#
#.#.#
##.##
#...#

X
#...#
#...#
.#.#.
..#..
.#.#.
#...#
#...#

Y
#...#
#...#
.#.#.
..#..
..#..
..#..
..#..

Z
#####
....#
...#.
..#..
.#...
#....
#####

0
.###.
#...#
#..##
#.#.#
##..#
#...#
.###.

1
..#..
.##..
..#..
..#..
..#..
..#..
.###.

2
.###.
#...#
....#
...#.
..#..
.#...
#####

3
.###.
#...#
....#
..##.
....#
#...#
.###.

4
...#.
..##.
.#.#.
#..#.
#####
...#.
...#.

5
#####
#....
####.
....#
....#
#...#
.###.

6
..##.
.#...
#....
####.
#...#
#...#
.###.

7
#####
....#
...#.
..#..
.#...
.#...
.#...

8
.###.
#...#
#...#
.###.
#...#
#...#
.###.

9
.###.
#...#
#...#
.####
....#
...#.
.##..

Б
#####
#....
#....
####.
#...#
#...#
####.

Г
#####
#....
#....
#....
#....
#....
#....

Д
.####
.#..#
.#..#
.#..#
.#..#
#####
#...#

Є
.###.
#...#
#....
####.
#....
#...#
.###.

Ж
#.#.#
#.#.#
.###.
..#..
.###.
#.#.#
#.#.#

З
####.
....#
....#
.###.
....#
....#
####.

И
#...#
#...#
#..##
#.#.#
##..#
#...#
#...#

Ї
#.#.#
.....
.###.
..#..
..#..
..#..
.###.

Й
.#.#.
#...#
#..##
#.#.#
##..#
#...#
#...#

Л
..###
.#..#
.#..#
.#..#
.#..#
.#..#
##..#

П
#####
#...#
#...#
#...#
#...#
#...#
#...#

Ф
..#..
.###.
#.#.#
#.#.#
#.#.#
.###.
..#..

Ц
#..#.
#..#.
#..#.
#..#.
#..#.
#####
....#

Ч
#...#
#...#
#...#
.####
....#
....#
....#

Ш
#.#.#
#.#.#
#.#.#
#.#.#
#.#.#
#.#.#
#####

Щ
#.#.#
#.#.#
#.#.#
#.#.#
#.#.#
#####
....#

Ь
#....
#....
#....
####.
#...#
#...#
####.

Ю
#..#.
#.#.#
#.#.#
###.#
#.#.#
#.#.#
#..#.

Я
.####
#...#
#...#
.####
..#.#
.#..#
#...#

.
.....
.....
.....
.....
.....
.....
..#..

,
.....
.....
.....
.....
.....
..#..
.#...

:
.....
.....
..#..
.....
.....
..#..
.....

;
.....
.....
..#..
.....
.....
..#..
.#...

-
.....
.....
.....
.###.
.....
.....
.....

+
.....
..#..
..#..
#####
..#..
..#..
.....

_
.....
.....
.....
.....
.....
.....
#####

/
....#
....#
...#.
..#..
.#...
#....
#....

\\
#....
#....
.#...
..#..
...#.
....#
....#

(
...#.
..#..
.#...
.#...
.#...
..#..
...#.

)
.#...
..#..
...#.
...#.
...#.
..#..
.#...

[
.###.
.#...
.#...
.#...
.#...
.#...
.###.

]
.###.
...#.
...#.
...#.
...#.
...#.
.###.

<
...#.
..#..
.#...
#....
.#...
..#..
...#.

>
.#...
..#..
...#.
....#
...#.
..#..
.#...

=
.....
.....
#####
.....
#####
.....
.....

%
##..#
##..#
...#.
..#..
.#...
#..##
#..##

*
.....
#.#.#
.###.
#####
.###.
#.#.#
.....

'
..#..
..#..
.....
.....
.....
.....
.....

"
.#.#.
.#.#.
.....
.....
.....
.....
.....

!
..#..
..#..
..#..
..#..
..#..
.....
..#..

?
.###.
#...#
....#
...#.
..#..
.....
..#..

|
..#..
..#..
..#..
..#..
..#..
..#..
..#..

~
.....
.....
.#...
#.#.#
...#.
.....
.....

^
..#..
.#.#.
#...#
.....
.....
.....
.....

×
.....
#...#
.#.#.
..#..
.#.#.
#...#
.....

°
.##..
#..#.
.##..
.....
.....
.....
.....

#
.#.#.
#####
.#.#.
.#.#.
#####
.#.#.
.....

·
.....
.....
.....
..#..
.....
.....
.....

←
.....
..#..
.#...
#####
.#...
..#..
.....

→
.....
..#..
...#.
#####
...#.
..#..
.....

↑
..#..
.###.
#.#.#
..#..
..#..
..#..
.....

↓
.....
..#..
..#..
..#..
#.#.#
.###.
..#..
"""

# кириличні літери, що збігаються з латинськими за формою
_ALIAS = {"А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O",
          "Р": "P", "С": "C", "Т": "T", "Х": "X", "І": "I", "У": "Y", "Ґ": "Г",
          "’": "'", "`": "'", "–": "-", "—": "-", "№": "#"}


def _parse_font():
    glyphs = {}
    for block in _FONT_SRC.strip().split("\n\n"):
        lines = block.strip("\n").split("\n")
        key, rows = lines[0].replace("\\\\", "\\"), lines[1:]
        assert len(rows) == 7 and all(len(r) == 5 for r in rows), key
        glyphs[key] = np.array([[c == "#" for c in r] for r in rows], dtype=bool)
    for k, v in _ALIAS.items():
        glyphs[k] = glyphs[v]
    glyphs[" "] = np.zeros((7, 5), bool)
    return glyphs


GLYPHS = _parse_font()
_ADV = {1: 7, 2: 12, 3: 18}            # крок символу залежно від масштабу
_mask_cache: dict = {}


def advance(scale):
    return _ADV.get(scale, 6 * scale)


def text_width(s, scale=1):
    adv = advance(scale)
    return max(0, len(s) * adv - (adv - 5 * scale))


def _text_mask(s, scale):
    key = (s, scale)
    m = _mask_cache.get(key)
    if m is None:
        adv = advance(scale)
        arr = np.zeros((7 * scale, max(1, text_width(s, scale))), dtype=np.uint8)
        for i, ch in enumerate(s):
            g = GLYPHS.get(ch, GLYPHS["?"])
            if scale > 1:
                g = np.kron(g, np.ones((scale, scale), dtype=bool))
            arr[:, i * adv:i * adv + g.shape[1]] |= g.astype(np.uint8) * 255
        m = Image.fromarray(arr, "L")
        if len(_mask_cache) > 4000:
            _mask_cache.clear()
        _mask_cache[key] = m
    return m


# ───────────────────── статичний фон ─────────────────────
PANEL = (14, 14, 395, H - 15)         # ліва панель
VP_X0 = 396                           # початок області візуалізації


def _build_base():
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    for x in range(VP_X0 + 40, W, 100):           # сітка простору
        d.line([(x, 0), (x, H)], fill=GRID)
    for y in range(20, H, 100):
        d.line([(0, y), (W, y)], fill=GRID)
    rnd = random.Random(7)
    for _ in range(int(150 * (W - VP_X0) * H / (804 * 800))):   # зорі
        x, y = rnd.randint(VP_X0 + 6, W - 4), rnd.randint(4, H - 4)
        b = rnd.randint(50, 200)
        d.point((x, y), fill=(b, b, b))
        if rnd.random() < 0.06:
            d.line([(x - 2, y), (x + 2, y)], fill=(b, b, b))
            d.line([(x, y - 2), (x, y + 2)], fill=(b, b, b))
    d.rectangle([PANEL[0], PANEL[1], PANEL[2], PANEL[3]], fill=BG, outline=FG)
    d.rectangle([PANEL[0] + 3, PANEL[1] + 3, PANEL[2] - 3, PANEL[3] - 3], outline=(70, 70, 70))
    return img


_BASE = None


def new_frame():
    global _BASE
    if _BASE is None:
        _BASE = _build_base()
    return Frame(_BASE.copy())


class Frame:
    """Один кадр + список «гарячих зон» (клікабельних областей)."""

    def __init__(self, img):
        self.img = img
        self.d = ImageDraw.Draw(img)
        self.hot: list = []

    def clear_panel(self):
        """Перемальовує ліву панель поверх елементів, що виступили з області візуалізації."""
        d = self.d
        d.rectangle([PANEL[0], PANEL[1], PANEL[2], PANEL[3]], fill=BG, outline=FG)
        d.rectangle([PANEL[0] + 3, PANEL[1] + 3, PANEL[2] - 3, PANEL[3] - 3], outline=(70, 70, 70))

    # ── текст ──
    def text(self, x, y, s, color=FG, scale=1, anchor="l"):
        s = str(s).upper()
        w = text_width(s, scale)
        if anchor == "r":
            x -= w
        elif anchor == "c":
            x -= w // 2
        if s:
            self.img.paste(color, (int(x), int(y)), _text_mask(s, scale))
        return w

    def kv(self, x, y, key, val, color=FG, right=None):
        """«КЛЮЧ / значення» як у бортовому комп'ютері."""
        w = self.text(x, y, f"{key} / ", DIM)
        self.text(x + w, y, val, color)
        if right is not None:
            self.text(PANEL[2] - 11, y, right, DIM, anchor="r")

    # ── примітиви ──
    def line(self, p, q, color=FG):
        self.d.line([p, q], fill=color)

    def hline(self, x1, x2, y, color=FG):
        self.d.line([(x1, y), (x2, y)], fill=color)

    def vline(self, x, y1, y2, color=FG):
        self.d.line([(x, y1), (x, y2)], fill=color)

    def rect(self, x1, y1, x2, y2, color=FG, fill=None):
        self.d.rectangle([x1, y1, x2, y2], outline=color, fill=fill)

    def dline(self, p, q, color=FG, dash=6, gap=4):
        (x1, y1), (x2, y2) = p, q
        L = math.hypot(x2 - x1, y2 - y1)
        if L == 0:
            return
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        t = 0.0
        while t < L:
            e = min(t + dash, L)
            self.d.line([(x1 + ux * t, y1 + uy * t), (x1 + ux * e, y1 + uy * e)], fill=color)
            t += dash + gap

    def drect(self, x1, y1, x2, y2, color=FAINT, dash=4, gap=3):
        self.dline((x1, y1), (x2, y1), color, dash, gap)
        self.dline((x2, y1), (x2, y2), color, dash, gap)
        self.dline((x2, y2), (x1, y2), color, dash, gap)
        self.dline((x1, y2), (x1, y1), color, dash, gap)

    def circle(self, cx, cy, r, color=FG, fill=None):
        self.d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, fill=fill)

    def dcircle(self, cx, cy, r, color=RING, segs=48):
        for i in range(0, segs, 2):
            a0, a1 = 360 * i / segs, 360 * (i + 1) / segs
            self.d.arc([cx - r, cy - r, cx + r, cy + r], a0, a1, fill=color)

    def corners(self, x1, y1, x2, y2, color=FG, n=10):
        for (x, y, sx, sy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
            self.d.line([(x, y), (x + sx * n, y)], fill=color)
            self.d.line([(x, y), (x, y + sy * n)], fill=color)

    def marker(self, kind, cx, cy, r=5, color=FG, fill=False):
        """Маркери класів: коло, квадрат, трикутник, ромб, хрест, плюс."""
        f = color if fill else None
        k = kind % 6
        if k == 0:
            self.d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, fill=f)
        elif k == 1:
            self.d.rectangle([cx - r, cy - r, cx + r, cy + r], outline=color, fill=f)
        elif k == 2:
            self.d.polygon([(cx, cy - r - 1), (cx + r + 1, cy + r), (cx - r - 1, cy + r)], outline=color, fill=f)
        elif k == 3:
            self.d.polygon([(cx, cy - r - 1), (cx + r + 1, cy), (cx, cy + r + 1), (cx - r - 1, cy)], outline=color, fill=f)
        elif k == 4:
            self.d.line([(cx - r, cy - r), (cx + r, cy + r)], fill=color)
            self.d.line([(cx - r, cy + r), (cx + r, cy - r)], fill=color)
        else:
            self.d.line([(cx - r - 1, cy), (cx + r + 1, cy)], fill=color)
            self.d.line([(cx, cy - r - 1), (cx, cy + r + 1)], fill=color)

    def paste_mask(self, mask_img, x, y, color=FG):
        self.img.paste(color, (int(x), int(y)), mask_img)

    # ── складені елементи ──
    def stat_box(self, x, y, w, h, label, value, vcolor=FG):
        self.rect(x, y, x + w, y + h, FG)
        self.text(x + 6, y + 7, label, DIM)
        self.text(x + 6, y + 21, value, vcolor, scale=2)

    def segbar(self, x, y, w, h, frac, n=28):
        step = w / n
        lit = int(round(max(0.0, min(1.0, frac)) * n))
        for i in range(n):
            x1 = int(x + i * step)
            x2 = int(x + (i + 1) * step) - 3
            self.d.rectangle([x1, y, max(x1, x2), y + h], fill=FG if i < lit else (38, 38, 38))

    def hot_add(self, rect, action):
        self.hot.append((rect, action))

    def hot_text(self, x, y, s, action, color=FG, scale=1):
        w = self.text(x, y, s, color, scale)
        self.hot_add((x - 2, y - 3, x + w + 2, y + 7 * scale + 3), action)
        return w
