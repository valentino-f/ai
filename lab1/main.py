from __future__ import annotations

import sys
import time
import traceback
from collections import deque

import tkinter as tk
from tkinter import filedialog

from PIL import Image, ImageTk

import hud
from app import App

CYR2LAT = dict(zip("йцукенгшщзфівапролдячсмить", "qwertyuiopasdfghjklzxcvbnm"))
CYR2LAT.update({"ы": "s", "ї": "]", "є": "'", "х": "[", "ж": ";", "б": ",", "ю": "."})

SPECIAL = {"tab": "tab", "space": "space", "return": "enter", "kp_enter": "enter",
           "left": "left", "right": "right", "plus": "plus", "kp_add": "plus", "equal": "equal",
           "minus": "minus", "kp_subtract": "minus", "f1": "f1", "f2": "f2", "f3": "f3",
           "f11": "f11", "escape": "escape"}

IMAGE_TYPES = [("Зображення", "*.bmp *.png *.jpg *.jpeg *.gif *.tif *.tiff"), ("Усі файли", "*.*")]


def key_name(ev):
    low = ev.keysym.lower()
    if low in SPECIAL:
        return SPECIAL[low]
    ch = (ev.char or "").lower()
    if len(ch) == 1 and ch.isprintable() and not ch.isspace():
        return CYR2LAT.get(ch, ch)
    if low.startswith("kp_") and low[3:].isdigit():
        return low[3:]
    return low


class Host:
    def __init__(self):
        if sys.platform.startswith("win"):
            try:
                import ctypes
                ctypes.windll.shcore.SetProcessDpiAwareness(1)
            except Exception: # noqa: BLE001
                pass
        self.root = tk.Tk()
        self.root.title("РОЗПІЗНАВАЧ — ЛР №1")
        self.root.configure(bg="black")
        self.root.minsize(640, 360)
        sw, sh = self.root.winfo_screenwidth(), self.root.winfo_screenheight()
        s = min(1.0, (sw - 80) / hud.W, (sh - 140) / hud.H)
        self.root.geometry(f"{int(hud.W * s)}x{int(hud.H * s)}+{int(sw * 0.04)}+{int(sh * 0.04)}")

        self.label = tk.Label(self.root, bg="black", bd=0, highlightthickness=0)
        self.label.pack(fill="both", expand=True)
        self.photo = None
        self.scale, self.off = 1.0, (0, 0)
        self.size_key = None
        self.cursor = ""
        self.fullscreen = False
        self.frames = deque()
        self.last_tick = time.time()
        self.last_render = 0.0

        self.root.bind("<Key>", self.on_key)
        self.label.bind("<ButtonPress-1>", lambda e: self.on_mouse("down", e))
        self.label.bind("<ButtonRelease-1>", lambda e: self.on_mouse("up", e))
        self.label.bind("<B1-Motion>", lambda e: self.on_mouse("move", e))
        self.label.bind("<Motion>", lambda e: self.on_mouse("move", e))
        self.label.bind("<Configure>", lambda e: setattr(self.app, "dirty", True))

        self.app = App(host=self)
        self.tick()

    def open_file(self, start):
        return filedialog.askopenfilename(parent=self.root, initialdir=start, title="Відкрити зображення",
                                          filetypes=IMAGE_TYPES) or None

    def open_files(self, start):
        res = filedialog.askopenfilenames(parent=self.root, initialdir=start, title="Додати зразки до класу",
                                          filetypes=IMAGE_TYPES)
        if isinstance(res, str):
            res = self.root.tk.splitlist(res)
        return list(res) or None

    def open_folder(self, start):
        return filedialog.askdirectory(parent=self.root, initialdir=start,
                                       title="Папка з підпапками класів (class_0, class_1, ...)") or None

    def on_key(self, ev):
        name = key_name(ev)
        if name == "f11":
            self.fullscreen = not self.fullscreen
            self.root.attributes("-fullscreen", self.fullscreen)
        elif name == "escape":
            if self.fullscreen:
                self.fullscreen = False
                self.root.attributes("-fullscreen", False)
        else:
            self.app.on_key(name)

    def to_logical(self, ev):
        return (ev.x - self.off[0]) / self.scale, (ev.y - self.off[1]) / self.scale

    def on_mouse(self, kind, ev):
        x, y = self.to_logical(ev)
        self.app.on_mouse(kind, x, y)
        if kind == "move":
            cur = "hand2" if self.app.hit(x, y) else ""
            r = self.app.pad_rect
            if self.app.pad_on and r and r[0] <= x < r[0] + r[2] and r[1] <= y < r[1] + r[3]:
                cur = "crosshair"
            if cur != self.cursor:
                self.cursor = cur
                self.label.configure(cursor=cur)

    def tick(self):
        now = time.time()
        self.app.tick(min(now - self.last_tick, 0.1))
        self.last_tick = now
        if self.app.dirty or now - self.last_render > 0.25:
            try:
                self.draw(now)
            except Exception:                                    # noqa: BLE001
                traceback.print_exc()
                self.app.dirty = False
        self.root.after(15, self.tick)

    def draw(self, now):
        while self.frames and now - self.frames[0] > 1.0:
            self.frames.popleft()
        self.app.fps = len(self.frames) + 1
        frame = self.app.render()
        self.frames.append(now)
        self.last_render = now

        lw, lh = max(2, self.label.winfo_width()), max(2, self.label.winfo_height())
        self.scale = min(lw / hud.W, lh / hud.H)
        iw, ih = int(hud.W * self.scale), int(hud.H * self.scale)
        if (iw, ih) != (hud.W, hud.H):
            if self.scale >= 2:
                flt = Image.Resampling.NEAREST
            elif self.scale > 1:
                flt = Image.Resampling.BILINEAR
            else:
                flt = Image.Resampling.BOX
            frame = frame.resize((iw, ih), flt)
        self.off = ((lw - iw) // 2, (lh - ih) // 2)
        if self.photo is not None and self.size_key == (iw, ih):
            self.photo.paste(frame)
        else:
            self.photo = ImageTk.PhotoImage(frame)
            self.size_key = (iw, ih)
            self.label.configure(image=self.photo)

    def run(self):
        self.root.mainloop()


def main():
    Host().run()


if __name__ == "__main__":
    main()
