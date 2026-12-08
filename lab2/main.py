import os
import tkinter as tk
from tkinter import filedialog
import numpy as np
from PIL import Image, ImageTk
import core

BG, FG, DIM, OK, BAD, CY = "#282828", "#ebdbb2", "#3c3836", "#b8bb26", "#cc241d", "#458588"
FONT, SMALL = ("Courier New", 10), ("Courier New", 7)
TYPES = [("Зображення", "*.png *.jpg *.jpeg *.bmp *.gif"), ("Усі файли", "*.*")]
G = core.G


def col(t, signed=False):
    t = max(-1.0, min(1.0, t))
    if signed and t < 0:
        return "#%02x%02x%02x" % (5, int(5 - 200 * t), int(5 - 250 * t))
    return "#%02x%02x%02x" % (int(5 + 250 * abs(t)), int(5 + 170 * abs(t)), 5)


def mat(cv, M, cell, signed=False, fmt=None, vmax=None, cw=None):
    M = np.atleast_2d(M)
    vmax = vmax or float(np.abs(M).max()) or 1.0
    cw = cw or cell
    for i, row in enumerate(M):
        for j, v in enumerate(row):
            x, y = j * cw, i * cell
            cv.create_rectangle(x, y, x + cw, y + cell, fill=col(v / vmax, signed), outline="#201500")
            if fmt:
                cv.create_text(x + cw / 2, y + cell / 2, text=format(v, fmt), font=SMALL,
                               fill=BG if abs(v / vmax) > .5 else FG)


def panel(parent, title):
    f = tk.Frame(parent, bg=BG, highlightbackground=DIM, highlightthickness=1)
    tk.Label(f, text="▌" + title, bg=BG, fg=FG, font=FONT, anchor="w").pack(fill="x", padx=4, pady=2)
    return f


def button(parent, text, cmd, fg=FG):
    return tk.Button(parent, text=text, command=cmd, bg=BG, fg=fg, activebackground=fg, activeforeground=BG,
                     relief="flat", bd=0, highlightbackground=fg, highlightthickness=1, font=FONT, padx=6, pady=2)


def canvas(parent, w, h):
    return tk.Canvas(parent, width=w, height=h, bg=BG, highlightthickness=0)


def label(parent, text="", fg=FG):
    return tk.Label(parent, text=text, bg=BG, fg=fg, font=FONT, anchor="w", justify="left")


def logbox(parent, h, w=44):
    t = tk.Text(parent, height=h, width=w, bg=BG, fg=FG, font=("Courier New", 9), relief="flat", wrap="word")
    t.tag_config("ok", foreground=OK)
    t.tag_config("bad", foreground=BAD)
    return t


def say(t, s, tag=None):
    t.insert("end", s + "\n", tag)
    t.see("end")


def thumb(cv, img, size):
    im = img.copy()
    im.thumbnail((size, size))
    cv.image = ImageTk.PhotoImage(im)
    cv.delete("all")
    cv.create_image(size // 2, size // 2, image=cv.image)


def load_image():
    p = filedialog.askopenfilename(filetypes=TYPES)
    return (os.path.basename(p), Image.open(p).convert("L")) if p else (None, None)


class PerceptronPage(tk.Frame):
    def __init__(self, app):
        super().__init__(app, bg=BG)
        self.S, self.net, self.hist, self.pending = [], None, [], None
        # колонка 1
        p = panel(self, "ВИБІРКА (ГРАФІЧНІ ФАЙЛИ)")
        p.pack(side="left", fill="y", padx=3)
        r = tk.Frame(p, bg=BG)
        r.pack(pady=3)
        button(r, "+ КЛАС A (+1)", lambda: self.add(1)).pack(side="left", padx=2)
        button(r, "+ КЛАС B (-1)", lambda: self.add(-1), CY).pack(side="left", padx=2)
        button(p, "ОЧИСТИТИ", self.clear, BAD).pack(pady=2)
        self.lb = tk.Listbox(p, width=26, height=14, bg=BG, fg=FG, selectbackground=FG, selectforeground=BG,
                             font=FONT, relief="flat", exportselection=False)
        self.lb.pack(padx=4, pady=3)
        self.lb.bind("<<ListboxSelect>>", lambda e: self.show())
        self.pic = canvas(p, 200, 200)
        self.pic.pack(pady=4)
        # колонка 2
        p = panel(self, "ОЗНАКОВІ ВЕКТОРИ")
        p.pack(side="left", fill="y", padx=3)
        label(p, "абсолютний (пікселі в комірці)").pack(anchor="w", padx=4)
        self.cabs = canvas(p, G * 30, G * 30)
        self.cabs.pack(padx=4, pady=3)
        label(p, "нормований (0..1)").pack(anchor="w", padx=4)
        self.cnrm = canvas(p, G * 30, G * 30)
        self.cnrm.pack(padx=4, pady=3)
        # колонка 3
        p = panel(self, "ПЕРЦЕПТРОН РОЗЕНБЛАТА")
        p.pack(side="left", fill="y", padx=3)
        f = tk.Frame(p, bg=BG)
        f.pack(padx=4)
        self.e = {}
        for i, (k, txt, v) in enumerate((("r", "крок r", "0.1"), ("b", "поріг b (пусто=випадк.)", ""),
                                         ("w", "w (пусто=випадк. 0..1)", ""))):
            label(f, txt).grid(row=i, column=0, sticky="w")
            self.e[k] = tk.Entry(f, width=6, bg=BG, fg=FG, insertbackground=FG, font=FONT, relief="flat",
                                 highlightbackground=DIM, highlightthickness=1)
            self.e[k].insert(0, v)
            self.e[k].grid(row=i, column=1, padx=4, pady=1)
        button(p, "ІНІЦІАЛІЗУВАТИ", self.init).pack(pady=4)
        label(p, "ваги w (синє < 0)").pack(anchor="w", padx=4)
        self.cw = canvas(p, G * 30, G * 30)
        self.cw.pack(padx=4, pady=3)
        self.lb_b = label(p, "b = -")
        self.lb_b.pack(anchor="w", padx=4)
        # колонка 4
        p = panel(self, "НАВЧАННЯ З УЧИТЕЛЕМ")
        p.pack(side="left", fill="both", expand=True, padx=3)
        r = tk.Frame(p, bg=BG)
        r.pack(pady=3)
        button(r, "КЛАСИФІКУВАТИ", self.classify).pack(side="left", padx=2)
        button(r, "✓ ПІДТВЕРДИТИ", self.confirm, OK).pack(side="left", padx=2)
        button(r, "✗ СПРОСТУВАТИ", self.refute, BAD).pack(side="left", padx=2)
        r = tk.Frame(p, bg=BG)
        r.pack(pady=3)
        button(r, "АВТО: 1 ЕПОХА", self.epoch).pack(side="left", padx=2)
        button(r, "АВТО: ДО ЗБІЖНОСТІ", self.until).pack(side="left", padx=2)
        self.status = label(p, "завантажте образи класів A і B")
        self.status.pack(anchor="w", padx=4, pady=3)
        label(p, "збіжність: кількість помилок на вибірці").pack(anchor="w", padx=4)
        self.chart_cv = canvas(p, 300, 100)
        self.chart_cv.pack(padx=4, pady=3)
        self.log = logbox(p, 12)
        self.log.pack(fill="both", expand=True, padx=4, pady=3)

    def cur(self):
        s = self.lb.curselection()
        return self.S[s[0]] if s else None

    def add(self, cls):
        for p in filedialog.askopenfilenames(filetypes=TYPES):
            img = Image.open(p).convert("L")
            a = core.features(img)
            self.S.append(dict(name=os.path.basename(p), img=img, cls=cls, a=a, x=core.norm01(a)))
            self.lb.insert("end", "%s  %s" % ("A" if cls > 0 else "B", os.path.basename(p)))
        self.select(len(self.S) - 1)

    def clear(self):
        self.S, self.pending, self.hist = [], None, []
        self.lb.delete(0, "end")
        self.pic.delete("all")
        for c in (self.cabs, self.cnrm):
            c.delete("all")
        self.chart()

    def select(self, i):
        if not self.S:
            return
        self.lb.selection_clear(0, "end")
        self.lb.selection_set(i % len(self.S))
        self.lb.see(i % len(self.S))
        self.show()

    def show(self):
        s = self.cur()
        if not s:
            return
        thumb(self.pic, s["img"], 200)
        for c, M, f in ((self.cabs, s["a"], ".0f"), (self.cnrm, s["x"], ".2f")):
            c.delete("all")
            mat(c, M.reshape(G, G), 30, fmt=f, vmax=float(M.max()) or 1)

    def init(self):
        g = lambda k: float(self.e[k].get()) if self.e[k].get().strip() else None
        self.net = core.Perceptron(r=g("r") or 0.1, w0=g("w"), b0=g("b"))
        self.hist, self.pending = [], None
        self.draw_w()
        say(self.log, "ІНІЦІАЛІЗАЦІЯ: r=%.3g, b=%.3f, w в [%.2f; %.2f]" % (self.net.r, self.net.b, self.net.w.min(), self.net.w.max()))
        self.chart()

    def draw_w(self):
        self.cw.delete("all")
        mat(self.cw, self.net.w.reshape(G, G), 30, signed=True, fmt=".2f")
        self.lb_b.config(text="b = %.3f   r = %.3g" % (self.net.b, self.net.r))

    def classify(self):
        s = self.cur()
        if not s:
            return self.status.config(text="оберіть образ у списку", fg=BAD)
        if not self.net:
            self.init()
        y, v = self.net.predict(s["x"])
        self.pending = (s, y)
        self.status.config(text="Σw·x − b = %+.3f  →  y = %+d  (клас %s)" % (v, y, "A" if y > 0 else "B"), fg=FG)
        say(self.log, "%s: y=%+d (клас %s). Підтвердьте або спростуйте." % (s["name"], y, "A" if y > 0 else "B"))

    def confirm(self):
        if not self.pending:
            return
        say(self.log, "+ підтверджено, ваги не змінюються", "ok")
        self.pending = None
        self.next()

    def refute(self):
        if not self.pending:
            return
        s, y = self.pending
        old = self.net.w.copy()
        self.net.correct(s["x"], -y)
        say(self.log, "- спростовано: d=%+d, Δw max=%.3f, b=%.3f" % (-y, np.abs(self.net.w - old).max(), self.net.b), "bad")
        self.pending = None
        self.draw_w()
        self.record()
        self.next()

    def next(self):
        self.select(self.lb.curselection()[0] + 1 if self.lb.curselection() else 0)

    def errors(self):
        return sum(self.net.predict(s["x"])[0] != s["cls"] for s in self.S)

    def record(self):
        e = self.errors()
        self.hist.append(e)
        self.chart()
        if e == 0:
            self.status.config(text="ЗБІЖНІСТЬ: 0 помилок з %d" % len(self.S), fg=OK)
        else:
            self.status.config(text="помилок на вибірці: %d з %d" % (e, len(self.S)), fg=FG)

    def epoch(self):
        if not self.S:
            return
        if not self.net:
            self.init()
        n = sum(self.net.correct(s["x"], s["cls"]) for s in self.S)
        self.draw_w()
        self.record()
        say(self.log, "епоха %d: корекцій %d, помилок %d" % (len(self.hist), n, self.hist[-1]), "ok" if n == 0 else None)
        return n

    def until(self):
        for _ in range(300):
            if self.epoch() == 0:
                return
        say(self.log, "300 епох без збіжності: класи, схоже, лінійно нероздільні", "bad")

    def chart(self):
        c = self.chart_cv
        c.delete("all")
        c.create_line(10, 90, 290, 90, fill=DIM)
        h = self.hist[-60:]
        if not h:
            return
        top = max(max(h), 1)
        pts = [(10 + i * 280 / max(len(h) - 1, 1), 90 - e * 75 / top) for i, e in enumerate(h)]
        if len(pts) > 1:
            c.create_line(*[v for p in pts for v in p], fill=FG)
        for x, y in pts:
            c.create_oval(x - 2, y - 2, x + 2, y + 2, fill=FG, outline=FG)
        c.create_text(12, 8, text="помилок: %d (макс %d), кроків: %d" % (h[-1], top, len(self.hist)), anchor="w", fill=FG, font=SMALL)


class NetPage(tk.Frame):
    def __init__(self, app):
        super().__init__(app, bg=BG)
        self.refs, self.unk, self.view = [None] * 3, None, 0
        self.hop = self.ham = None
        self.mode = tk.StringVar(value="hop")
        p = panel(self, "ЕТАЛОНИ (3 КЛАСИ) І НЕВІДОМИЙ")
        p.pack(side="left", fill="y", padx=3)
        self.thumbs, self.bips = [], []
        for k in range(4):
            r = tk.Frame(p, bg=BG)
            r.pack(pady=3, padx=4, anchor="w")
            button(r, "ЕТАЛОН %d" % (k + 1) if k < 3 else "НЕВІДОМИЙ", lambda k=k: self.load(k), FG if k < 3 else CY).pack(anchor="w")
            t, b = canvas(r, 90, 90), canvas(r, 8 * 11, 8 * 11)
            t.pack(side="left")
            b.pack(side="left", padx=4)
            t.bind("<Button-1>", lambda e, k=k: self.set_view(k))
            self.thumbs.append(t)
            self.bips.append(b)
        p = panel(self, "ОЗНАКИ (клік по мініатюрі)")
        p.pack(side="left", fill="y", padx=3)
        self.vl = label(p, "")
        self.vl.pack(anchor="w", padx=4)
        label(p, "абсолютний вектор").pack(anchor="w", padx=4)
        self.cabs = canvas(p, G * 30, G * 30)
        self.cabs.pack(padx=4, pady=3)
        self.vl2 = label(p, "")
        self.vl2.pack(anchor="w", padx=4)
        self.cvec = canvas(p, G * 30, G * 30)
        self.cvec.pack(padx=4, pady=3)
        p = panel(self, "МЕРЕЖА І МАТРИЦЯ ВАГ")
        p.pack(side="left", fill="y", padx=3)
        r = tk.Frame(p, bg=BG)
        r.pack(pady=3)
        for t, v in (("ХОПФІЛД", "hop"), ("ХЕМІНГ", "ham")):
            tk.Radiobutton(r, text=t, variable=self.mode, value=v, command=self.refresh, bg=BG, fg=FG, selectcolor=BG,
                           activebackground=BG, activeforeground=FG, font=FONT).pack(side="left", padx=4)
        self.wl = label(p, "завантажте 3 еталони")
        self.wl.pack(anchor="w", padx=4)
        self.cw = canvas(p, 256, 256)
        self.cw.pack(padx=4, pady=3)
        button(p, "ПОКАЗАТИ ЧИСЛА МАТРИЦІ", self.numbers).pack(pady=3)
        p = panel(self, "КЛАСИФІКАЦІЯ І АНАЛІЗ")
        p.pack(side="left", fill="both", expand=True, padx=3)
        button(p, "КЛАСИФІКУВАТИ НЕВІДОМИЙ", self.classify, OK).pack(pady=3)
        self.proc = canvas(p, 440, 150)
        self.proc.pack(padx=4, pady=3)
        self.log = logbox(p, 16, 50)
        self.log.pack(fill="both", expand=True, padx=4, pady=3)

    def load(self, k):
        name, img = load_image()
        if not img:
            return
        a = core.features(img)
        xn = core.norm01(a)
        d = dict(name=name, img=img, a=a, xn=xn, xb=core.bipolar(xn), xh=core.centered(a))
        if k < 3:
            self.refs[k] = d
        else:
            self.unk = d
        thumb(self.thumbs[k], img, 90)
        self.bips[k].delete("all")
        mat(self.bips[k], d["xb"].reshape(G, G), 11, signed=True, vmax=1)
        self.build()
        self.set_view(k)

    def build(self):
        if all(self.refs):
            self.hop = core.Hopfield([r["xb"] for r in self.refs])
            self.ham = core.Hamming([r["xh"] for r in self.refs])
        self.refresh()

    def set_view(self, k):
        self.view = k
        self.refresh()

    def refresh(self):
        d = (self.refs + [self.unk])[self.view]
        hop = self.mode.get() == "hop"
        self.cabs.delete("all")
        self.cvec.delete("all")
        if d:
            self.vl.config(text="вектор: " + ("еталон %d" % (self.view + 1) if self.view < 3 else "невідомий") + " (" + d["name"] + ")")
            mat(self.cabs, d["a"].reshape(G, G), 30, fmt=".0f", vmax=float(d["a"].max()) or 1)
            self.vl2.config(text="бінарний -1/+1 (Хопфілд)" if hop else "нормований -1..1 (Хемінг)")
            v = d["xb"] if hop else d["xh"]
            mat(self.cvec, v.reshape(G, G), 30, signed=True, fmt="+.0f" if hop else ".2f", vmax=1)
        self.cw.delete("all")
        if not all(self.refs):
            return
        if hop:
            self.wl.config(text="W: %dx%d, w_ii=0; m=%d, ліміт 0.15n≈%.1f" % (core.N, core.N, 3, 0.15 * core.N))
            mat(self.cw, self.hop.W, 4, signed=True)
        else:
            self.wl.config(text="W¹: 3x%d (w=x/2), b=n/2=%g, ε=%.3f" % (core.N, self.ham.b, self.ham.eps))
            mat(self.cw, self.ham.W1, 40, signed=True, cw=4)

    def numbers(self):
        if not all(self.refs):
            return
        M = self.hop.W if self.mode.get() == "hop" else self.ham.W1
        top = tk.Toplevel(self, bg=BG)
        top.title("Матриця ваг")
        t = tk.Text(top, width=160, height=40, bg=BG, fg=FG, font=("Courier New", 8), wrap="none")
        t.pack(fill="both", expand=True)
        t.insert("end", np.array2string(M, max_line_width=100000, threshold=10 ** 7, precision=2, suppress_small=True))

    def classify(self):
        if not (all(self.refs) and self.unk):
            return say(self.log, "потрібні 3 еталони і невідомий образ", "bad")
        u = self.unk
        X = [r["xb"] for r in self.refs]
        say(self.log, "─── невідомий: %s ───" % u["name"])
        ov = np.array(X) @ np.array(X).T / core.N
        off = np.abs(ov[~np.eye(3, dtype=bool)]).max()
        if off > 0.5:
            say(self.log, "увага: еталони схожі (макс. перекриття %.2f), можливі перехресні асоціації" % off, "bad")
        # хопфілд
        hist, conv = self.hop.run(u["xb"])
        f = hist[-1]
        d = [int((f != x).sum()) for x in X]
        k = int(np.argmin(d))
        if d[k] == 0:
            hv, tag = "клас %d" % (k + 1), "ok"
        elif min(core.N - x for x in d) == 0:
            hv, tag = "інверсний образ класу %d (дзеркальний атрактор)" % (int(np.argmax(d)) + 1), "bad"
        else:
            hv, tag = "хибний (неіснуючий) образ, найближчий клас %d" % (k + 1), "bad"
        say(self.log, "ХОПФІЛД: ітерацій %d, %s; E: %.0f → %.0f" % (len(hist) - 1, "стабілізовано" if conv else "цикл/ліміт", self.hop.energy(hist[0]), self.hop.energy(f)))
        say(self.log, "  відстані до еталонів: %s → %s" % (d, hv), tag)
        # хемінг
        y1, h2, c2, w = self.ham.run(u["xh"])
        say(self.log, "ХЕМІНГ: y¹ = %s" % np.round(y1, 1))
        say(self.log, "  MaxNet: ітерацій %d, y² = %s → %s" % (len(h2) - 1, np.round(h2[-1], 1), "клас %d" % (w + 1) if w is not None else "неоднозначно"), "ok" if w is not None else "bad")
        if w is not None and d[k] == 0 and k != w:
            say(self.log, "  мережі дали різні відповіді", "bad")
        self.draw_proc(hist, y1, h2[-1])

    def draw_proc(self, hist, y1, y2):
        c = self.proc
        c.delete("all")
        if self.mode.get() == "hop":
            show = hist[:8]
            for i, y in enumerate(show):
                ox = i * 55
                c.create_text(ox + 22, 6, text="t=%d" % i, fill=FG, font=SMALL)
                for j, v in enumerate(y):
                    x0, y0 = ox + (j % G) * 6, 14 + (j // G) * 6
                    c.create_rectangle(x0, y0, x0 + 6, y0 + 6, fill=FG if v > 0 else BG, outline="#201500")
                c.create_text(ox + 22, 72, text="E=%.0f" % self.hop.energy(y), fill=DIM, font=SMALL)
        else:
            for row, (nm, v) in enumerate((("y¹", y1), ("y²", y2))):
                top = max(float(np.max(y1)), 1)
                for k, val in enumerate(v):
                    y0 = 15 + row * 60 + k * 16
                    c.create_text(4, y0 + 6, text="%s к%d" % (nm, k + 1), anchor="w", fill=FG, font=SMALL)
                    c.create_rectangle(50, y0, 50 + 360 * val / top, y0 + 12, fill=FG if val > 0 else BG, outline=DIM)
                    c.create_text(54 + 360 * val / top, y0 + 6, text="%.1f" % val, anchor="w", fill=CY, font=SMALL)


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("NEURAL CONSOLE")
        self.configure(bg=BG)
        bar = tk.Frame(self, bg=BG)
        bar.pack(fill="x", padx=8, pady=6)
        label(bar, "◢ NEURAL CONSOLE").pack(side="left")
        self.pages = [PerceptronPage(self), NetPage(self)]
        for i, t in enumerate(("01 ПЕРЦЕПТРОН", "02 ХОПФІЛД / ХЕМІНГ")):
            button(bar, t, lambda i=i: self.show(i)).pack(side="right", padx=2)
        self.show(0)

    def show(self, i):
        for p in self.pages:
            p.pack_forget()
        self.pages[i].pack(fill="both", expand=True, padx=8, pady=4)


if __name__ == "__main__":
    App().mainloop()
