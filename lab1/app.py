from __future__ import annotations

import os
import time

import numpy as np
from PIL import Image, ImageDraw

import core
from screens import GRIDS, INK_NAMES, VARIANTS3, Screens, short


class Sample:

    def __init__(self, img, name, label=None, path=None):
        self.img, self.name, self.label, self.path = img, name, label, path
        self.feat = None
        self.abs_v = self.norm_v = None
        self._disp = {}

    def compute(self, p):
        self.feat = core.extract_features(self.img, p.cols, p.rows, p.ink, p.crop)
        self.abs_v = self.feat.vector
        self.norm_v = core.normalize(self.abs_v, p.norm_mode)
        self._disp = {}
        return self

    @property
    def empty(self):
        return self.feat is None or self.feat.total == 0

    def display(self, S):
        if S not in self._disp:
            w, h = self.img.size
            sc = min(S / w, S / h)
            dw, dh = max(1, int(w * sc)), max(1, int(h * sc))
            m = Image.fromarray(self.feat.mask.astype(np.uint8) * 255)
            self._disp[S] = (m.resize((dw, dh), Image.BOX if sc < 1 else Image.NEAREST), sc, dw, dh)
        return self._disp[S]


class App(Screens):
    def __init__(self, host=None, base_dir=None, autoload=True):
        self.host = host
        self.base = base_dir or os.path.dirname(os.path.abspath(__file__))
        self.out_dir = os.path.join(self.base, "output")
        self.mode, self.view = 1, 1
        self.cols, self.rows = 4, 5
        self.norm_mode, self.ink, self.crop = "sum", "auto", True
        self.dist = "euclid"          # норма для режиму 2
        self.v3 = 0                   # варіант класифікації для режиму 3
        self.cur = None               # поточне / невідоме зображення
        self.refs = {}                # режим 2: мітка → еталон
        self.slots = ["0", "1", "2", "3"]
        self.sel = "0"
        self.seq, self.fed = [], 0    # режим 3: навчальна послідовність
        self.clf = core.AdaptiveClassifier()
        self.last_fed = None
        self.playing, self.rate, self._acc = False, 1.0, 0.0
        self.decision = None
        self.pad_on, self.pad_img, self.pad_draw, self.pad_rect = False, None, None, None
        self._last_pt = None
        self.saved = None
        self.msg, self.msg_t = "", 0.0
        self.fps, self.dirty = 0, True
        self.hot, self.hover = [], None
        self.start_dir = self.base
        if autoload:
            self.autoload()

    # ───────────────────────── допоміжне ─────────────────────────
    def flash(self, s):
        self.msg, self.msg_t, self.dirty = s, time.time(), True

    @property
    def method(self):
        return VARIANTS3[self.v3][0] if self.mode == 3 else "center"

    @property
    def metric(self):
        return VARIANTS3[self.v3][1] if self.mode == 3 else self.dist

    def labels(self):
        ls = set(self.slots) | set(self.refs) | set(self.clf.clusters) | {s.label for s in self.seq}
        return sorted(ls, key=core.natural_key)

    def mk(self, label):
        ls = self.labels()
        return ls.index(label) if label in ls else 0

    def make_sample(self, path, label=None):
        s = Sample(core.load_image(path), os.path.basename(path), label, path)
        return s.compute(self)

    def autoload(self):
        for name in ("train_images", os.path.join("dataset", "train")):
            root = os.path.join(self.base, name)
            if os.path.isdir(root):
                try:
                    data = core.scan_dataset(root)
                    self._take_refs(data)
                    self._take_seq(data, play=False)
                    self.start_dir = root
                    return
                except Exception as e:             # noqa: BLE001
                    self.flash(f"ПОМИЛКА ЗАВАНТАЖЕННЯ: {e}")

    def _take_refs(self, data):
        self.refs.clear()
        for lbl, paths in data.items():
            self.refs[lbl] = self.make_sample(paths[0], lbl)
        self.classify()

    def _take_seq(self, data, play=True):
        self.seq = [self.make_sample(p, lbl) for lbl, paths in data.items() for p in paths]
        self.reset_model()
        self.playing = play and bool(self.seq)

    def recompute_all(self):
        for s in [self.cur, self.last_fed, *self.refs.values(), *self.seq]:
            if s is not None:
                s.compute(self)
        self.clf.reset()
        for s in self.seq[:self.fed]:
            if not s.empty:
                self.clf.learn(s.label, s.norm_v)
        self.saved = None
        self.classify()

    def reset_model(self):
        self.clf.reset()
        self.fed, self.last_fed, self.playing, self._acc = 0, None, False, 0.0
        self.classify()
        self.dirty = True

    def classify(self):
        self.decision = None
        c = self.cur
        if c is None or c.empty:
            return
        if self.mode == 2:
            centers = {l: s.norm_v for l, s in self.refs.items() if not s.empty}
            if centers:
                self.decision = core.classify_by_centers(c.norm_v, centers, self.dist)
        elif self.mode == 3:
            self.decision = self.clf.classify(c.norm_v, *VARIANTS3[self.v3])

    def set_cur(self, sample):
        self.cur = sample.compute(self) if sample.feat is None else sample
        self.saved = None
        self.classify()
        self.dirty = True

    def feed(self):
        if self.fed >= len(self.seq):
            self.playing = False
            return False
        s = self.seq[self.fed]
        self.fed += 1
        self.last_fed = s
        if not s.empty:
            self.clf.learn(s.label, s.norm_v)
        self.classify()
        self.dirty = True
        return True

    def _ask(self, what):
        return getattr(self.host, what)(self.start_dir) if self.host else None

    def act_open(self):
        path = self._ask("open_file")
        if path:
            self.pad_on = False
            self.start_dir = os.path.dirname(path)
            self.set_cur(self.make_sample(path))
            self.flash(f"ЗАВАНТАЖЕНО: {short(os.path.basename(path), 40)}")

    def act_ref(self):
        if self.mode != 2:
            return self.act_open()
        path = self._ask("open_file")
        if path:
            self.start_dir = os.path.dirname(path)
            self.refs[self.sel] = self.make_sample(path, self.sel)
            self.classify()
            self.dirty = True
            self.flash(f"ЕТАЛОН КЛАСУ {self.sel}: {short(os.path.basename(path), 36)}")

    def act_folder(self):
        folder = self._ask("open_folder")
        if not folder:
            return
        data = core.scan_dataset(folder)
        if not data:
            return self.flash("У ПАПЦІ НЕМАЄ ЗОБРАЖЕНЬ")
        self.start_dir = folder
        if self.mode == 3:
            self._take_seq(data, play=True)
            self.flash(f"ПОСЛІДОВНІСТЬ: {len(self.seq)} ЗРАЗКІВ, {len(data)} КЛАСІВ")
        else:
            self._take_refs(data)
            self.flash(f"ЕТАЛОНИ: {len(data)} КЛАСІВ ІЗ ПАПКИ")
        self.dirty = True

    def act_add(self):
        if self.mode != 3:
            return
        paths = self._ask("open_files")
        if paths:
            self.start_dir = os.path.dirname(paths[0])
            self.seq += [self.make_sample(p, self.sel) for p in paths]
            self.playing = True
            self.flash(f"+{len(paths)} ЗРАЗКІВ У КЛАС {self.sel}")

    def act_save(self):
        try:
            if self.mode == 3:
                path = core.save_model(self.out_dir, self.clf, self.seq[:self.fed],
                                       self.cols, self.rows, self.norm_mode)
            elif self.cur is not None and not self.cur.empty:
                path = core.save_vector(self.out_dir, self.cur.name, self.cols, self.rows,
                                        self.cur.abs_v, self.cur.norm_v, self.norm_mode, self.cur.label)
            else:
                return self.flash("НІЧОГО ЗБЕРІГАТИ")
            self.saved = path
            self.flash(f"ЗБЕРЕЖЕНО: {os.path.relpath(path, self.base)}")
        except OSError as e:
            self.flash(f"ПОМИЛКА ЗАПИСУ: {e}")

    def step_file(self, d):
        if self.cur is None or not self.cur.path:
            return
        folder = os.path.dirname(self.cur.path)
        names = sorted((n for n in os.listdir(folder) if n.lower().endswith(core.IMG_EXT)), key=core.natural_key)
        cur = os.path.basename(self.cur.path)
        if cur in names:
            n = names[(names.index(cur) + d) % len(names)]
            self.set_cur(self.make_sample(os.path.join(folder, n)))

    def pad_new(self):
        self.pad_img = Image.new("RGB", (240, 240), "white")
        self.pad_draw = ImageDraw.Draw(self.pad_img)
        self.set_cur(Sample(self.pad_img, "ПОЛОТНО"))

    def act_draw(self):
        self.pad_on = not self.pad_on
        if self.pad_on:
            self.view = 1
            self.pad_new()
        self.dirty = True

    def act_clear(self):
        if self.pad_on:
            self.pad_new()
        else:
            self.cur, self.decision = None, None
        self.dirty = True

    def pad_point(self, x, y):
        px, py, pw, ph = self.pad_rect
        return ((x - px) * 240 / pw, (y - py) * 240 / ph)

    def act_tab(self):
        self.mode = self.mode % 3 + 1
        self.pad_on = False
        self.playing = False
        self.classify()

    def act_grid(self):
        i = GRIDS.index((self.cols, self.rows)) if (self.cols, self.rows) in GRIDS else -1
        self.cols, self.rows = GRIDS[(i + 1) % len(GRIDS)]
        self.recompute_all()
        self.flash(f"СІТКА {self.cols}×{self.rows} = {self.cols * self.rows} ОЗНАК")

    def act_norm(self):
        keys = list(core.NORMS)
        self.norm_mode = keys[(keys.index(self.norm_mode) + 1) % len(keys)]
        self.recompute_all()
        self.flash(f"НОРМУВАННЯ: {core.NORMS[self.norm_mode]}")

    def act_crop(self):
        self.crop = not self.crop
        self.recompute_all()
        self.flash("ЛОКАЛІЗАЦІЯ (ОБРІЗКА ПО ОБРАЗУ): " + ("УВІМК" if self.crop else "ВИМК"))

    def act_ink(self):
        keys = list(INK_NAMES)
        self.ink = keys[(keys.index(self.ink) + 1) % len(keys)]
        self.recompute_all()
        self.flash("КОЛІР ТУШІ: " + INK_NAMES[self.ink])

    def act_method(self):
        if self.mode == 2:
            keys = list(core.DISTANCES)
            self.dist = keys[(keys.index(self.dist) + 1) % len(keys)]
        elif self.mode == 3:
            self.v3 = (self.v3 + 1) % len(VARIANTS3)
        self.classify()
        self.dirty = True

    def act_select(self, d):
        if self.mode == 1:
            return self.step_file(d)
        ls = self.labels()
        self.sel = ls[(ls.index(self.sel) + d) % len(ls)] if self.sel in ls else ls[0]

    def act_newclass(self):
        nums = [int(l) for l in self.labels() if l.isdigit()]
        new = str(max(nums) + 1 if nums else 0)
        self.slots.append(new)
        self.sel = new

    def act_play(self):
        if self.mode == 3 and self.seq:
            if self.fed >= len(self.seq):
                self.reset_model()
            self.playing = not self.playing

    def act_step(self):
        if self.mode == 3:
            self.playing = False
            if not self.feed():
                self.flash("ПОСЛІДОВНІСТЬ ЗАВЕРШЕНО")

    def act_rate(self, f):
        self.rate = min(32.0, max(0.25, self.rate * f))

    def act_reset(self):
        if self.mode == 3:
            self.reset_model()
            self.flash("МОДЕЛЬ СКИНУТО")
        elif self.mode == 2:
            self.refs.clear()
            self.classify()
            self.flash("ЕТАЛОНИ ОЧИЩЕНО")
        else:
            self.cur = None

    def act(self, name):
        simple = {"tab": self.act_tab, "open": self.act_open, "ref": self.act_ref,
                  "folder": self.act_folder, "add": self.act_add, "draw": self.act_draw,
                  "clear": self.act_clear, "grid": self.act_grid, "norm": self.act_norm,
                  "crop": self.act_crop, "ink": self.act_ink, "method": self.act_method,
                  "save": self.act_save, "newclass": self.act_newclass, "play": self.act_play,
                  "step": self.act_step, "reset": self.act_reset,
                  "left": lambda: self.act_select(-1), "right": lambda: self.act_select(1),
                  "faster": lambda: self.act_rate(2.0), "slower": lambda: self.act_rate(0.5)}
        if name in simple:
            simple[name]()
        elif name.startswith("view"):
            self.view = int(name[4:])
            self.pad_on = self.pad_on and self.view == 1
        elif name.startswith("mode"):
            self.mode = int(name[4:])
            self.pad_on = False
            self.playing = False
            self.classify()
        elif name.startswith("sel:"):
            self.sel = name[4:]
        self.dirty = True

    KEYMAP = {"tab": "tab", " ": "play", "space": "play", "enter": "step", "return": "step",
              "left": "left", "right": "right", "plus": "faster", "equal": "faster",
              "minus": "slower", "+": "faster", "=": "faster", "-": "slower",
              "o": "open", "e": "ref", "f": "folder", "a": "add", "d": "draw", "c": "clear",
              "g": "grid", "n": "norm", "b": "crop", "i": "ink", "m": "method", "s": "save",
              "k": "newclass", "r": "reset", "f1": "mode1", "f2": "mode2", "f3": "mode3",
              "1": "view1", "2": "view2", "3": "view3", "4": "view4"}

    def on_key(self, key):
        name = self.KEYMAP.get(key)
        if name:
            try:
                self.act(name)
            except Exception as e:                  # noqa: BLE001
                self.flash(f"ПОМИЛКА: {e}")

    def hit(self, x, y):
        for (x1, y1, x2, y2), action in reversed(self.hot):
            if x1 <= x <= x2 and y1 <= y <= y2:
                return action
        return None

    def on_mouse(self, kind, x, y):
        if self.pad_on and self.view == 1 and self.pad_rect:
            px, py, pw, ph = self.pad_rect
            inside = px <= x < px + pw and py <= y < py + ph
            if kind == "down" and inside:
                self._last_pt = self.pad_point(x, y)
                self._stroke(self._last_pt, self._last_pt)
                return
            if kind == "move" and self._last_pt is not None:
                pt = self.pad_point(min(max(x, px), px + pw - 1), min(max(y, py), py + ph - 1))
                self._stroke(self._last_pt, pt)
                self._last_pt = pt
                return
            if kind == "up":
                self._last_pt = None
        if kind == "down":
            a = self.hit(x, y)
            if a:
                try:
                    self.act(a)
                except Exception as e:              # noqa: BLE001
                    self.flash(f"ПОМИЛКА: {e}")
        elif kind == "move":
            h = self.hit(x, y)
            if h != self.hover:
                self.hover, self.dirty = h, True

    def _stroke(self, a, b, r=7):
        d = self.pad_draw
        d.line([a, b], fill="black", width=2 * r)
        for p in (a, b):
            d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill="black")
        self.cur.compute(self)
        self.classify()
        self.dirty = True

    def tick(self, dt):
        if self.playing and self.mode == 3:
            self._acc += dt * self.rate * 2.0
            while self._acc >= 1.0 and self.playing:
                self._acc -= 1.0
                if not self.feed():
                    self.flash("НАВЧАННЯ ЗАВЕРШЕНО")
        if self.msg and time.time() - self.msg_t > 6.0:
            self.msg, self.dirty = "", True
