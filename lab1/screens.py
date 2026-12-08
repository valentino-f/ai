from __future__ import annotations

import math
import os
import time

import numpy as np

import core
import hud
from hud import DIM, FAINT, FG, PANEL, RING

MODES = {1: "ВЕКТОР ОЗНАК", 2: "МЕТОД ЕТАЛОНІВ", 3: "НАВЧАННЯ З ВЧИТЕЛЕМ"}
VIEW_NAMES = {
    1: ("ЗОБРАЖЕННЯ", "ВЕКТОРИ", "РАДАР", "ТАБЛИЦЯ"),
    2: ("ЗОБРАЖЕННЯ", "ВЕКТОРИ", "ПРОСТІР", "ВІДСТАНІ"),
    3: ("ЗОБРАЖЕННЯ", "ВЕКТОРИ", "ПРОСТІР", "КЛАСТЕРИ"),
}
GRIDS = [(4, 5), (5, 5), (6, 6), (5, 4), (8, 8), (3, 3)]          # (стовпців, рядків)
VARIANTS3 = [("center", "euclid"), ("center", "cheb"), ("center", "manh"), ("ortho", "euclid")]
INK_NAMES = {"auto": "АВТО", "dark": "ЧОРНИЙ", "light": "БІЛИЙ"}
GRIDCOL = (92, 92, 92)
X0, X1 = 27, 384                      # межі вмісту лівої панелі
VX0 = 430                             # ліва межа вмісту області візуалізації
VR = hud.W - 24                       # права межа
VW = VR - VX0                         # ширина області візуалізації
BOT = hud.PANEL[3]                    # нижня межа лівої панелі
TB = (hud.W - 223, 14, hud.W - 14, 60)  # рамка стану вгорі праворуч


def short(s, n):
    s = str(s).upper()
    if len(s) <= n:
        return s
    base, ext = os.path.splitext(s)
    return (base[:max(1, n - len(ext) - 1)] + "~" + ext)[:n]


def fmt_vec(vals, decimals=None):
    if decimals is None:
        return "; ".join(str(int(v)) for v in vals)
    return "; ".join(f"{v:.{decimals}f}" for v in vals)


def wrap(prefix, body, width):
    """Переносить «prefix(body)» по роздільниках ';' на рядки не довші за width символів."""
    out, line = [], prefix + "("
    parts = body.split("; ")
    for i, p in enumerate(parts):
        tok = p + (";" if i < len(parts) - 1 else ")")
        if len(line) + len(tok) + 1 > width and line.strip():
            out.append(line.rstrip())
            line = " " * (len(prefix) + 1)
        line += tok + " "
    out.append(line.rstrip())
    return out


def val_text(v, width_px, integer=False):
    """Число, що влізає у комірку шириною width_px."""
    if integer:
        return str(int(v))
    for dec in (4, 3, 2, 1, 0):
        s = f"{v:.{dec}f}"
        if hud.text_width(s) <= width_px - 3:
            return s
    return ""


class Screens:
    # ═════════════════════════ кадр ═════════════════════════
    def render(self):
        f = hud.new_frame()
        self.pad_rect = None
        {1: self.view_image, 2: self.view_vectors, 3: self.view_space, 4: self.view_table}[self.view](f)
        f.clear_panel()                     # усе, що виступило за межі області візуалізації, ховається
        f.rect(*TB, FG, fill=(0, 0, 0))
        self.draw_panel(f)
        self.draw_topbox(f)
        self.draw_tabs(f)
        self.draw_msg(f)
        self.hot = f.hot
        self.dirty = False
        return f.img

    # ═════════════════════════ ліва панель ═════════════════════════
    def draw_panel(self, f):
        f.text(X0, 26, "РОЗПІЗНАВАЧ", FG, 3)
        f.text(X1, 32, "ЛР 01", FG, anchor="r")
        f.text(X0, 52, "АДАПТИВНА СИСТЕМА РОЗПІЗНАВАННЯ", DIM)
        f.hline(X0, X1, 67)
        f.text(X0, 81, "ОБЧИСЛЮВАЧ / V-04", DIM)
        live = int(time.time() * 2) % 2 == 0
        f.text(X1, 81, "LIVE", FG, anchor="r")
        if live:
            f.d.rectangle([X1 - 44, 83, X1 - 40, 87], fill=FG)
        f.rect(X0, 92, X1, 119, FG)
        f.text(X0 + 11, 98, MODES[self.mode], FG, 2)
        f.hot_add((X0, 92, X1, 119), "tab")

        P = self.panel_data()
        f.kv(X0, 132, *P["dest"][0])
        f.kv(X0, 147, *P["dest"][1])
        f.hline(X0, X1, 161)
        f.text(X0, 175, "ТЕЛЕМЕТРІЯ ОЗНАК")
        f.text(X1, 175, P["tele"], DIM, anchor="r")
        for i, (lab, val) in enumerate(P["boxes"]):
            bx = X0 + (i % 2) * 185
            by = 185 + (i // 2) * 48
            f.stat_box(bx, by, 172, 42, lab, val)
        y = 337
        f.hline(X0, X1, y)
        need = sum(32 + 15 * len(rows) + 6 for _, _, rows in P["secs"]) + 21 + 14 * len(P["flavor"])
        pad = max(0, min(24, (BOT - 99 - 337 - need) // len(P["secs"])))
        for k, (title, right, rows) in enumerate(P["secs"]):
            f.text(X0, y + 14, title)
            if right:
                f.text(X1, y + 14, right, DIM, anchor="r")
            ly = y + 32
            for r in rows:
                self.panel_row(f, ly, *r)
                ly += 15
            if k == len(P["secs"]) - 1 and P["bar"]:
                f.text(X0, ly + 5, P["bar"][0], DIM)
                f.segbar(X0 + 105, ly + 5, 222, 7, P["bar"][1])
                ly += 21
                for line in P["flavor"]:
                    if ly < BOT - 99:
                        f.text(X0, ly, line, FG)
                        ly += 14
            y = ly + 6 + pad
            f.hline(X0, X1, y)
        self.draw_legend(f, P["legend"])
        n = len(self.labels())
        f.text(X0, BOT - 20, f"КЛАСІВ {n}  FPS {self.fps}  ШВИДКІСТЬ {self.rate:.2f}X", DIM)

    def panel_row(self, f, y, key, val, col=FG, right=None, mk=None):
        x = X0
        if mk is not None:
            kind, selected, winner = mk
            if selected:
                f.text(X0, y, ">", FG)
            f.marker(kind, X0 + 16, y + 3, 3, FG if winner else DIM, fill=winner)
            x = X0 + 28
        f.kv(x, y, key, val, col)
        if right is not None:
            f.text(X1, y, right, FG if (mk and mk[2]) else DIM, anchor="r")

    def draw_legend(self, f, rows):
        f.hline(X0, X1, BOT - 93)
        y = BOT - 83
        for row in rows:
            x = X0
            for key, label, action in row:
                w = f.text(x, y, key, FG) + f.text(x + hud.text_width(key) + 7, y, label, DIM) + 7
                if action:
                    f.hot_add((x - 2, y - 3, x + w + 2, y + 10), action)
                x += w + 14
            y += 14

    # ═════════════════════════ вміст панелі за режимами ═════════════════════════
    def box_geom(self, c):
        if c is None or c.feat is None or c.feat.bbox is None:
            return 0, 0
        x1, y1, x2, y2 = c.feat.bbox
        return x2 - x1, y2 - y1

    def score_text(self, d, lbl):
        if d is None or lbl not in d.scores:
            return None
        if d.method == "ortho":
            return f"{d.viol[lbl]} ПОРУШ."
        return f"{d.scores[lbl]:.4f}"

    def class_rows(self, d, naming):
        rows = []
        for l in self.labels()[:7]:
            win = bool(d and d.winner == l)
            val, col = naming(l)
            rows.append((f"КЛАС {l}", val, col, self.score_text(d, l), (self.mk(l), l == self.sel, win)))
        return rows

    def panel_data(self):
        c, d = self.cur, self.decision
        view = VIEW_NAMES[self.mode][self.view - 1]
        ft = c.feat if c else None
        bw, bh = self.box_geom(c)
        dens = (ft.total / (bw * bh)) if (ft and bw and bh) else 0.0
        conf = d.margin if d else 0.0
        win = f"КЛАС {d.winner}" if d and d.winner is not None else "—"
        ink = "—"
        if ft:
            ink = ("ЧОРНИЙ" if ft.ink == "dark" else "БІЛИЙ") + (" (АВТО)" if self.ink == "auto" else "")
        tele = core.NORMS[self.norm_mode]
        pad = "АКТИВНЕ" if self.pad_on else "ВИМК"
        common_sys = [("НОРМУВАННЯ", core.NORMS[self.norm_mode]), ("ПОЛОТНО", pad)]
        L_TAB = ("TAB", "РЕЖИМ", "tab")
        L_VIEW = ("1-4", "ВИД", None)
        L_NORM = ("N", "НОРМУВАННЯ", "norm")
        L_CROP = ("B", "ОБРІЗКА", "crop")
        L_GRID = ("G", "СІТКА", "grid")
        L_SAVE = ("S", "ЗБЕРЕГТИ", "save")
        L_DRAW = ("D", "МАЛЮВАТИ", "draw")

        if self.mode == 1:
            mn = int(c.abs_v.min()) if c else 0
            mx = int(c.abs_v.max()) if c else 0
            return dict(
                dest=[("ФАЙЛ", short(c.name, 34) if c else "—", FG), ("ВИД", view, DIM)],
                tele=tele,
                boxes=[("СІТКА", f"{self.cols}×{self.rows}"), ("ОЗНАК", str(self.cols * self.rows)),
                       ("РОЗМІР", f"{ft.size[0]}×{ft.size[1]}" if ft else "—"),
                       ("ПІКСЕЛІВ ТУШІ", str(ft.total) if ft else "—"),
                       ("МАКС. КОМІРКА", str(mx) if c else "—"),
                       ("ЩІЛЬНІСТЬ", f"{100 * dens:.1f}%" if ft else "—")],
                secs=[("ПАРАМЕТРИ ОБРАЗУ", None, [
                          ("КОЛІР ТУШІ", ink, FG), ("ЛОКАЛІЗАЦІЯ", "УВІМК" if self.crop else "ВИМК", FG),
                          ("ОБЛАСТЬ СІТКИ", f"{bw}×{bh} ПІКС" if bw else "—", FG),
                          ("СІТКА", f"{self.cols} СТОВП × {self.rows} РЯД", FG)]),
                      ("ВЕКТОР ОЗНАК", None, [
                          ("СУМА X", str(ft.total) if ft else "—", FG), ("МІН / МАКС", f"{mn} / {mx}", FG),
                          ("СУМА XN", f"{c.norm_v.sum():.4f}" if c else "—", FG),
                          ("ЗБЕРЕЖЕНО", "ТАК" if self.saved else "НІ", FG)]),
                      ("СИСТЕМИ", None, [("ЗАВАНТАЖЕННЯ", "BMP PNG JPG", FG)] + common_sys)],
                bar=("ЗАПОВНЕННЯ", dens / 0.5),
                flavor=["НЕМАЄ ЕКІПАЖУ", "ТІЛЬКИ ПІКСЕЛІ", "ДИВИСЬ У ТЕМРЯВУ"],
                legend=[[L_TAB, ("O", "ВІДКРИТИ", "open"), ("←→", "ФАЙЛ", None)],
                        [L_DRAW, L_GRID, L_SAVE],
                        [L_VIEW, L_NORM, L_CROP, ("I", "ТУШ", "ink")]])

        if self.mode == 2:
            nm = core.DISTANCES[self.dist][0]
            refs = self.refs

            def naming(l):
                r = refs.get(l)
                return (short(r.name, 15), FG) if r else ("ПОРОЖНЬО", DIM)

            return dict(
                dest=[("НЕВІДОМИЙ", short(c.name, 30) if c else "—", FG), ("ВИД", view, DIM)],
                tele=tele,
                boxes=[("НОРМА", nm), ("ЕТАЛОНІВ", f"{len(refs)} З {len(self.labels())}"),
                       ("ПЕРЕМОЖЕЦЬ", win), ("ВІДСТАНЬ", f"{d.scores[d.winner]:.4f}" if d and d.winner is not None else "—"),
                       ("ВПЕВНЕНІСТЬ", f"{100 * conf:.0f}%" if d else "—"), ("ОЗНАК", str(self.cols * self.rows))],
                secs=[("ЕТАЛОНИ", "ВІДСТАНЬ", self.class_rows(d, naming)),
                      ("РІШЕННЯ", None, [("МЕТОД", "ПОРІВНЯННЯ З ЕТАЛОНОМ", FG), ("НОРМА", nm, FG),
                                         ("КЛАС", d.winner if d and d.winner is not None else "—", FG)]),
                      ("СИСТЕМИ", None, common_sys)],
                bar=("ВПЕВНЕНІСТЬ", conf),
                flavor=["НЕМАЄ ЕКІПАЖУ", "ДИВИСЬ У ТЕМРЯВУ"],
                legend=[[L_TAB, ("O", "НЕВІДОМИЙ", "open"), ("E", "ЕТАЛОН", "ref")],
                        [("←→", "КЛАС", None), ("K", "НОВИЙ КЛАС", "newclass"), ("F", "ПАПКА", "folder")],
                        [("M", "НОРМА", "method"), L_DRAW, L_SAVE],
                        [L_VIEW, L_NORM, L_CROP, L_GRID]])

        # режим 3
        clus = self.clf.clusters
        var = VARIANTS3[self.v3]

        def naming3(l):
            k = clus.get(l)
            return (f"N={k.n} СКВ {k.spread:.4f}", FG) if k else ("N=0", DIM)

        mname = ("ЦЕНТРИ / " + core.DISTANCES[var[1]][0]) if var[0] == "center" else "ОРТОГОНАЛЬНІ ОБЛАСТІ"
        total = len(self.seq)
        state = "ЗАВЕРШЕНО" if total and self.fed >= total else ("ЙДЕ" if self.playing else "ПАУЗА")
        last = f"{self.fed} З {total}" + (f" / КЛАС {self.last_fed.label}" if self.last_fed else "")
        if var[0] == "ortho":
            score_box = ("ПОРУШЕНЬ", str(d.viol[d.winner]) if d and d.winner is not None else "—")
        else:
            score_box = ("ВІДСТАНЬ", f"{d.scores[d.winner]:.4f}" if d and d.winner is not None else "—")
        return dict(
            dest=[("ЗРАЗОК", last, FG), ("ВИД", view, DIM)],
            tele=tele,
            boxes=[("ЗРАЗКІВ", f"{self.fed}/{total}"), ("КЛАСТЕРІВ", str(len(clus))),
                   ("ПЕРЕМОЖЕЦЬ", win), score_box,
                   ("ВПЕВНЕНІСТЬ", f"{100 * conf:.0f}%" if d else "—"), ("ШВИДКІСТЬ", f"{self.rate:.2f}X")],
            secs=[("КЛАСТЕРИ", "ПОРУШЕНЬ" if var[0] == "ortho" else "ВІДСТАНЬ", self.class_rows(d, naming3)),
                  ("РІШЕННЯ", None, [("МЕТОД", mname, FG), ("ВЧИТЕЛЬ", "КЛАС " + (self.last_fed.label if self.last_fed else "—"), FG),
                                     ("ПРИМІТКА", d.note if d and d.note else "—", FG)]),
                  ("СИСТЕМИ", None, [("ПЛЕЄР", state, FG), ("НОРМУВАННЯ", core.NORMS[self.norm_mode], FG)])],
            bar=("ВПЕВНЕНІСТЬ", conf),
            flavor=["ДИВИСЬ У ТЕМРЯВУ"],
            legend=[[L_TAB, ("O", "НЕВІДОМИЙ", "open"), ("F", "ПАПКА", "folder"), ("A", "ДОДАТИ", "add")],
                    [("ПРОБІЛ", "ПУСК/ПАУЗА", "play"), ("ENTER", "КРОК", "step"), ("R", "СКИД", "reset")],
                    [("+/-", "ШВИДКІСТЬ", None), ("M", "МЕТОД", "method"), ("←→", "КЛАС", None), L_DRAW],
                    [L_VIEW, L_GRID, ("N", "НОРМ.", "norm"), L_CROP, L_SAVE]])

    # ═════════════════════════ верхня панель, вкладки, повідомлення ═════════════════════════
    def draw_topbox(self, f):
        f.text(TB[0] + 9, 25, "РОЗПІЗНАВАЧ / " + VIEW_NAMES[self.mode][self.view - 1], FG)
        if self.mode == 3:
            st = "НАВЧАННЯ" if self.playing else ("ГОТОВО" if self.fed else "ОЧІКУЮ")
        else:
            st = ("РІШЕННЯ ГОТОВЕ" if self.decision else "ОБРАЗ ГОТОВИЙ") if self.cur else "ОЧІКУЮ ДАНІ"
        f.text(TB[0] + 9, 43, st, FG)
        sim = "SIM LIVE" if (self.mode != 3 or self.playing) else "SIM PAUSE"
        f.text(TB[2] - 9, 43, sim, FG, anchor="r")

    def draw_tabs(self, f):
        x = VX0
        for i, name in enumerate(VIEW_NAMES[self.mode], 1):
            s = f"{i} {name}"
            w = hud.text_width(s)
            active = i == self.view
            f.text(x, 24, s, FG if active else DIM)
            if active:
                f.hline(x, x + w, 36, FG)
            f.hot_add((x - 4, 18, x + w + 4, 40), f"view{i}")
            x += w + 26

    def draw_msg(self, f):
        if self.msg:
            f.text(VX0, hud.H - 22, "> " + self.msg, DIM)

    # ═════════════════════════ елементи графіки ═════════════════════════
    def draw_frame(self, f, s, x, y, S, title, pad=False, selected=False, hint="O ВІДКРИТИ", action="open"):
        f.text(x, y - 16, title, DIM)
        f.corners(x - 2, y - 2, x + S + 1, y + S + 1, FG if (pad or selected) else (150, 150, 150))
        f.rect(x, y, x + S - 1, y + S - 1, (34, 34, 34))
        if s is None or s.feat is None:
            if S < 150:
                f.text(x + S // 2, y + S // 2 - 3, "ПОРОЖНЬО", FAINT, anchor="c")
            else:
                f.text(x + S // 2, y + S // 2 - 8, "НЕМАЄ ЗОБРАЖЕННЯ", DIM, anchor="c")
                f.text(x + S // 2, y + S // 2 + 8, hint, DIM, anchor="c")
            if action:
                f.hot_add((x, y, x + S, y + S), action)
            return
        m, sc, dw, dh = s.display(S)
        ox, oy = x + (S - dw) // 2, y + (S - dh) // 2
        f.paste_mask(m, ox, oy, FG)
        if pad:
            self.pad_rect = (ox, oy, dw, dh)
            f.text(x + S - 4, y + 5, "ПОЛОТНО: МАЛЮЙТЕ МИШЕЮ", DIM, anchor="r")
        elif action:
            f.hot_add((x, y, x + S, y + S), action)
        ft = s.feat
        if ft.bbox is None:
            f.text(x + S // 2, y + S - 16, "ПОРОЖНЄ ЗОБРАЖЕННЯ", DIM, anchor="c")
            return
        bx1, by1, bx2, by2 = ft.bbox
        gx1, gy1 = ox + bx1 * sc, oy + by1 * sc
        gx2, gy2 = ox + bx2 * sc, oy + by2 * sc
        cols, rows = ft.counts.shape[1], ft.counts.shape[0]
        for i in range(cols + 1):
            xx = int(gx1 + (gx2 - gx1) * i / cols)
            f.dline((xx, int(gy1)), (xx, int(gy2)), GRIDCOL if 0 < i < cols else FG, 4, 3)
        for j in range(rows + 1):
            yy = int(gy1 + (gy2 - gy1) * j / rows)
            f.dline((int(gx1), yy), (int(gx2), yy), GRIDCOL if 0 < j < rows else FG, 4, 3)
        cw, ch = (gx2 - gx1) / cols, (gy2 - gy1) / rows
        if cw >= 34 and ch >= 14:
            mx = ft.counts.max()
            for j in range(rows):
                for i in range(cols):
                    t = str(int(ft.counts[j, i]))
                    tx, ty = int(gx1 + i * cw) + 4, int(gy1 + j * ch) + 4
                    f.rect(tx - 2, ty - 2, tx + hud.text_width(t) + 1, ty + 8, (0, 0, 0), fill=(0, 0, 0))
                    f.text(tx, ty, t, FG if ft.counts[j, i] == mx else DIM)

    def draw_matrix(self, f, x, y, w, title, mat, integer, ch=20):
        rows, cols = mat.shape
        f.text(x, y, title, DIM)
        cw = w / cols
        top = y + 15
        mx = float(mat.max()) or 1.0
        hi = np.unravel_index(int(np.argmax(mat)), mat.shape)
        for r in range(rows):
            for c in range(cols):
                x1, x2 = int(x + c * cw), int(x + (c + 1) * cw) - 3
                y1 = top + r * (ch + 1)
                lvl = int(10 + 56 * mat[r, c] / mx)
                f.rect(x1, y1, x2, y1 + ch - 1, (44, 44, 44), fill=(lvl, lvl, lvl))
                t = val_text(mat[r, c], x2 - x1, integer)
                f.text((x1 + x2) // 2, y1 + (ch - 7) // 2, t, FG, anchor="c")
        x1, x2 = int(x + hi[1] * cw), int(x + (hi[1] + 1) * cw) - 3
        f.rect(x1, top + hi[0] * (ch + 1), x2, top + hi[0] * (ch + 1) + ch - 1, FG)
        return top + rows * (ch + 1)

    def bars(self, f, x, y, w, h, vals, title, overlay=None, ov_label=None):
        n = len(vals)
        vm = max(float(np.max(vals)) if n else 0.0, float(np.max(overlay)) if overlay is not None else 0.0) or 1.0
        f.text(x, y - 14, title, DIM)
        f.text(x + w, y - 14, f"МАКС {vm:.4g}", DIM, anchor="r")
        f.rect(x - 1, y - 1, x + w, y + h, (40, 40, 40))
        bw = w / n
        imax = int(np.argmax(vals)) if n else 0
        step = max(1, math.ceil(18 / bw))
        for i, v in enumerate(vals):
            x1, x2 = int(x + i * bw) + 1, int(x + (i + 1) * bw) - 1
            hh = int((h - 1) * float(v) / vm)
            if hh > 0:
                f.d.rectangle([x1, y + h - 1 - hh, max(x1, x2), y + h - 1], fill=FG if i == imax else (176, 176, 176))
            if (i + 1) % step == 0:
                f.text(int(x + (i + 0.5) * bw), y + h + 4, str(i + 1), DIM if i == imax else FAINT, anchor="c")
        if overlay is not None:
            pts = [(int(x + (i + 0.5) * bw), int(y + h - 1 - (h - 1) * float(v) / vm)) for i, v in enumerate(overlay)]
            for a, b in zip(pts, pts[1:]):
                f.dline(a, b, FG, 5, 3)
            for p in pts:
                f.marker(0, p[0], p[1], 2, FG, fill=True)
            if ov_label:
                f.text(x + w - 4, y + 4, ov_label, FG, anchor="r")

    def draw_scores(self, f, x, y, w, title):
        d = self.decision
        f.text(x, y - 16, title, DIM)
        if d is None or not d.scores:
            f.text(x, y + 4, "ЧЕКАЮ НА НЕВІДОМИЙ ОБРАЗ" if self.cur is None else "МОДЕЛЬ ЩЕ НЕ ГОТОВА", DIM)
            return
        mx = max(d.scores.values()) or 1.0
        labels = [l for l in self.labels() if l in d.scores]
        bar_x, bar_w = x + 78, w - 78 - 92
        for i, l in enumerate(labels):
            yy = y + i * 24
            win = l == d.winner
            f.marker(self.mk(l), x + 6, yy + 7, 4, FG if win else DIM, fill=win)
            f.text(x + 20, yy + 4, f"КЛАС {l}", FG if win else DIM)
            f.rect(bar_x, yy, bar_x + bar_w, yy + 14, (44, 44, 44))
            fill = max(1, int(bar_w * d.scores[l] / mx)) if d.scores[l] > 0 else 0
            if fill:
                f.d.rectangle([bar_x + 1, yy + 1, bar_x + min(fill, bar_w - 1), yy + 13], fill=FG if win else (96, 96, 96))
            f.text(x + w, yy + 4, self.score_text(d, l), FG if win else DIM, anchor="r")
        yy = y + len(labels) * 24 + 14
        f.text(x, yy, f"КЛАС {d.winner}", FG, 3)
        f.text(x, yy + 30, f"ВПЕВНЕНІСТЬ {100 * d.margin:.0f}%   {d.note}".strip(), DIM)

    # ═════════════════════════ вид 1: зображення ═════════════════════════
    def view_image(self, f):
        c = self.cur
        if self.mode == 1:
            self.draw_frame(f, c, VX0, 96, 470, "ЗОБРАЖЕННЯ" if not self.pad_on else "ПОЛОТНО", pad=self.pad_on)
            if c:
                m_abs = c.feat.counts
                m_norm = c.norm_v.reshape(m_abs.shape)
                mx = VX0 + 520
                mw = min(VR - mx, m_abs.shape[1] * 130)
                tall = 26 if m_abs.shape[0] <= 6 else 20
                y = self.draw_matrix(f, mx, 80, mw, "АБСОЛЮТНИЙ ВЕКТОР X (ПІКСЕЛІВ У КОМІРЦІ)", m_abs, True, tall)
                y = self.draw_matrix(f, mx, y + 22, mw, "НОРМОВАНИЙ ВЕКТОР XN", m_norm, False, tall)
                form = {"sum": "XN = X / СУМА(X)", "max": "XN = X / МАКС(X)", "l2": "XN = X / |X|"}[self.norm_mode]
                f.text(mx, y + 14, form, DIM)
                self.bars(f, VX0, hud.H - 300, VW, 80, c.abs_v, "ВЕКТОР ОЗНАК X")
                self.bars(f, VX0, hud.H - 160, VW, 80, c.norm_v, "НОРМОВАНИЙ ВЕКТОР XN")
            return
        # режими 2 і 3: смуга класів
        f.text(VX0, 80, "ЕТАЛОНИ (КЛІК — ВИБІР КЛАСУ)" if self.mode == 2 else
               "НАВЧАЛЬНА ПОСЛІДОВНІСТЬ — ОСТАННІЙ ЗРАЗОК КОЖНОГО КЛАСУ", DIM)
        d = self.decision
        last = {}
        for s in self.seq[:self.fed]:
            last[s.label] = s
        for i, l in enumerate(self.labels()[:6]):
            x = VX0 + i * 156
            s = self.refs.get(l) if self.mode == 2 else last.get(l)
            win = bool(d and d.winner == l)
            self.draw_frame(f, s, x, 112, 120, "", selected=(l == self.sel), hint="", action=f"sel:{l}")
            if win:
                f.rect(x - 6, 106, x + 125, 238, FG)
            f.marker(self.mk(l), x + 7, 252, 4, FG if win else DIM, fill=win)
            n = self.clf.clusters[l].n if (self.mode == 3 and l in self.clf.clusters) else None
            f.text(x + 18, 248, f"{'> ' if l == self.sel else ''}КЛАС {l}" + (f" N={n}" if n is not None else ""),
                   FG if l == self.sel else DIM)
        if self.mode == 2:
            self.draw_frame(f, c, VX0, 306, 300, "НЕВІДОМИЙ ОБРАЗ" if not self.pad_on else "ПОЛОТНО", pad=self.pad_on)
            self.draw_scores(f, VX0 + 380, 306, min(640, VR - VX0 - 380), "ВІДСТАНІ ДО ЕТАЛОНІВ · НОРМА " + core.DISTANCES[self.dist][0])
        else:
            self.draw_frame(f, self.last_fed, VX0, 306, 260, "ПОТОЧНИЙ ЗРАЗОК")
            self.draw_frame(f, c, VX0 + 300, 306, 260, "НЕВІДОМИЙ ОБРАЗ" if not self.pad_on else "ПОЛОТНО", pad=self.pad_on)
            self.draw_scores(f, VX0 + 640, 306, VR - VX0 - 640, "ОЦІНКА ПО КЛАСТЕРАХ")
        if c and not c.empty:
            ym, mw = 650, (VW - 60) // 2
            self.draw_matrix(f, VX0, ym, mw, "АБСОЛЮТНИЙ ВЕКТОР X", c.feat.counts, True)
            self.draw_matrix(f, VX0 + mw + 60, ym, mw, "НОРМОВАНИЙ ВЕКТОР XN", c.norm_v.reshape(c.feat.counts.shape), False)

    # ═════════════════════════ вид 2: вектори ═════════════════════════
    def text_block(self, f, x, y, s, caption):
        f.text(x, y, caption, DIM)
        y += 15
        maxc = 160
        for pre, vec, dec in (("X  = ", s.abs_v, None), ("XN = ", s.norm_v, 4 if len(s.abs_v) <= 25 else 3)):
            for line in wrap(pre, fmt_vec(vec, dec), maxc)[:4]:
                f.text(x, y, line, FG if pre.startswith("X ") else DIM)
                y += 12
            y += 3
        return y

    def view_vectors(self, f):
        s = self.cur
        d = self.decision
        if s is None:
            s = self.last_fed
        if s is None or s.empty:
            f.text(VX0, 100, "НЕМАЄ ВЕКТОРА — ВІДКРИЙТЕ ЗОБРАЖЕННЯ (O)", DIM)
            f.hot_add((VX0, 90, 900, 120), "open")
            return
        y = 84
        cap = {1: "ВЕКТОР ОЗНАК ЗОБРАЖЕННЯ", 2: "ВЕКТОР НЕВІДОМОГО ОБРАЗУ", 3: "ВЕКТОР НЕВІДОМОГО ОБРАЗУ"}[self.mode]
        y = self.text_block(f, VX0, y, s, f"{cap} · {short(s.name, 30)} · {self.cols}×{self.rows} = {len(s.abs_v)}")
        if self.mode == 3 and self.last_fed is not None and self.last_fed is not s and not self.last_fed.empty:
            y = self.text_block(f, VX0, y + 4, self.last_fed,
                                f"ПОТОЧНИЙ НАВЧАЛЬНИЙ ЗРАЗОК · КЛАС {self.last_fed.label} · {short(self.last_fed.name, 24)}")
        ov, ovl = None, None
        if d and d.winner is not None:
            if self.mode == 2 and d.winner in self.refs:
                ov, ovl = self.refs[d.winner].norm_v, f"ЕТАЛОН КЛАСУ {d.winner}"
            elif self.mode == 3 and d.winner in self.clf.clusters:
                ov, ovl = self.clf.clusters[d.winner].mean, f"ЦЕНТР КЛАСТЕРА {d.winner}"
        room = hud.H - 70 - (y + 30)
        h = max(50, (room - 60) // 2)
        self.bars(f, VX0, y + 30, VW, h, s.abs_v, "АБСОЛЮТНИЙ ВЕКТОР X")
        self.bars(f, VX0, y + 30 + h + 56, VW, h, s.norm_v, "НОРМОВАНИЙ ВЕКТОР XN", ov, ovl)

    # ═════════════════════════ вид 3: простір ознак / радар ═════════════════════════
    def view_space(self, f):
        if self.mode == 1:
            return self.view_radar(f)
        cx0, cy0, pw, ph = 440, 100, VR - 450, hud.H - 170
        f.text(VX0, 80, "ПРОЕКЦІЯ ПРОСТОРУ ОЗНАК НА ДВІ ГОЛОВНІ КОМПОНЕНТИ (PCA)", DIM)
        pts = {}
        if self.mode == 2:
            pts = {l: [s.norm_v] for l, s in self.refs.items() if not s.empty}
        else:
            pts = {l: list(c.members) for l, c in self.clf.clusters.items() if c.n}
        base = [v for vs in pts.values() for v in vs]
        c = self.cur if (self.cur is not None and not self.cur.empty) else None
        if not base and c is None:
            f.text(VX0, 110, "НЕМАЄ ТОЧОК: ЗАВАНТАЖТЕ ЕТАЛОНИ (F) АБО ЗАПУСТІТЬ НАВЧАННЯ (ПРОБІЛ)", DIM)
            return
        allv = base + ([c.norm_v] if c else [])
        mu, comps = core.pca_basis(base if len(base) >= 2 else allv)
        P = {l: core.pca_project(np.array(vs), mu, comps) for l, vs in pts.items()}
        U = core.pca_project(c.norm_v[None, :], mu, comps)[0] if c else None
        every = np.vstack([p for p in P.values()] + ([U[None, :]] if U is not None else []))
        lo, hi = every.min(axis=0), every.max(axis=0)
        span = np.maximum(hi - lo, 1e-9)
        sc = 0.8 * min(pw / span[0], ph / span[1])
        mid = (lo + hi) / 2
        ox, oy = cx0 + pw / 2, cy0 + ph / 2

        def T(p):
            return (int(ox + (p[0] - mid[0]) * sc), int(oy + (p[1] - mid[1]) * sc))

        f.hline(cx0, cx0 + pw, int(oy), (30, 30, 30))
        f.vline(int(ox), cy0, cy0 + ph, (30, 30, 30))
        d = self.decision
        centers = {}
        for l, arr in P.items():
            cen = arr.mean(axis=0)
            centers[l] = T(cen)
            r = min(300, max(16, int(np.hypot(*(arr - cen).T).mean() * sc * 1.6))) if len(arr) > 1 else 22
            win = bool(d and d.winner == l)
            f.dcircle(*centers[l], r, (150, 150, 150) if win else RING)
            if len(arr) > 1:
                for p in arr:
                    q = T(p)
                    f.marker(self.mk(l), q[0], q[1], 2, FG if win else DIM)
            f.marker(self.mk(l), *centers[l], 6, FG, fill=win)
            f.text(centers[l][0] + 12, centers[l][1] - 18, f"КЛАС {l}", FG if win else DIM)
        if U is not None:
            u = T(U)
            if d and d.winner in centers:
                f.dline(u, centers[d.winner], FG, 7, 4)
                mx_, my_ = (u[0] + centers[d.winner][0]) // 2, (u[1] + centers[d.winner][1]) // 2
                f.text(mx_ + 8, my_ - 12, self.score_text(d, d.winner) or "", FG)
            f.rect(u[0] - 5, u[1] - 5, u[0] + 5, u[1] + 5, FG, fill=FG)
            f.rect(u[0] - 9, u[1] - 9, u[0] + 9, u[1] + 9, FG)
            f.text(u[0] + 14, u[1] - 4, "НЕВІДОМИЙ", FG)

    def view_radar(self, f):
        s = self.cur
        f.text(VX0, 80, "РАДАР ОЗНАК: КОЖНА ВІСЬ — ОДНА КОМІРКА СІТКИ (НОРМОВАНЕ ЗНАЧЕННЯ)", DIM)
        if s is None or s.empty:
            f.text(VX0, 110, "НЕМАЄ ЗОБРАЖЕННЯ — O", DIM)
            return
        v = s.norm_v
        n = len(v)
        cx, cy, R = VX0 + VW // 2, (hud.H + 60) // 2, (hud.H - 190) // 2
        vm = float(v.max()) or 1.0
        for k in (0.25, 0.5, 0.75, 1.0):
            f.dcircle(cx, cy, int(R * k), RING if k < 1 else (80, 80, 80), 72)
        pts = []
        for i in range(n):
            a = -math.pi / 2 + 2 * math.pi * i / n
            f.line((cx, cy), (int(cx + R * math.cos(a)), int(cy + R * math.sin(a))), (36, 36, 36))
            pts.append((cx + R * v[i] / vm * math.cos(a), cy + R * v[i] / vm * math.sin(a)))
            if n <= 40:
                f.text(int(cx + (R + 16) * math.cos(a)), int(cy + (R + 16) * math.sin(a)) - 3, str(i + 1), DIM, anchor="c")
        for a, b in zip(pts, pts[1:] + pts[:1]):
            f.line((int(a[0]), int(a[1])), (int(b[0]), int(b[1])), FG)
        for p in pts:
            f.marker(0, int(p[0]), int(p[1]), 2, FG, fill=True)
        f.text(cx, cy + 4, f"МАКС {vm:.4f}", DIM, anchor="c")

    # ═════════════════════════ вид 4: таблиця / відстані / кластери ═════════════════════════
    def view_table(self, f):
        {1: self.table_cells, 2: self.table_refs, 3: self.table_clusters}[self.mode](f)

    def table_cells(self, f):
        s = self.cur
        f.text(VX0, 80, "ТАБЛИЦЯ ОЗНАК ПО КОМІРКАХ", DIM)
        if s is None or s.empty:
            f.text(VX0, 110, "НЕМАЄ ЗОБРАЖЕННЯ — O", DIM)
            return
        n, per = len(s.abs_v), 22
        blocks = math.ceil(n / per)
        bw = min(380, VW // blocks)
        tot = float(s.abs_v.sum()) or 1.0
        for b in range(blocks):
            x = VX0 + b * bw
            f.text(x, 104, "№  РЯД КОЛ       X       XN    %", DIM)
            f.hline(x, x + 36 * 7, 116, (50, 50, 50))
            for k in range(per):
                i = b * per + k
                if i >= n:
                    break
                r, c = divmod(i, self.cols)
                y = 122 + k * 15
                top = s.abs_v[i] == s.abs_v.max()
                col = FG if top else DIM
                f.text(x, y, f"{i + 1:>2}", col)
                f.text(x + 28, y, f"{r + 1:>2} {c + 1:>2}", col)
                f.text(x + 98, y, f"{int(s.abs_v[i]):>5}", col)
                f.text(x + 154, y, f"{s.norm_v[i]:.4f}", col)
                f.text(x + 210, y, f"{100 * s.abs_v[i] / tot:>4.1f}", col)

    def table_refs(self, f):
        f.text(VX0, 80, "ВЕКТОРИ ЕТАЛОНІВ: АБСОЛЮТНИЙ X ТА НОРМОВАНИЙ XN", DIM)
        y = 98
        for l in self.labels()[:6]:
            s = self.refs.get(l)
            f.marker(self.mk(l), VX0 + 5, y + 3, 3, FG, fill=l == self.sel)
            if s is None or s.empty:
                f.text(VX0 + 18, y, f"КЛАС {l} / ПОРОЖНЬО", DIM)
                y += 16
                continue
            f.text(VX0 + 18, y, f"КЛАС {l} / {short(s.name, 28)}", FG)
            y += 13
            for pre, vec, dec, col in (("X  = ", s.abs_v, None, FG), ("XN = ", s.norm_v, 3, DIM)):
                for line in wrap(pre, fmt_vec(vec, dec), 150)[:2]:
                    f.text(VX0 + 18, y, line, col)
                    y += 11
            y += 8
        d = self.decision
        y0 = y + 20
        f.text(VX0, y0, "ВІДСТАНІ ДО НЕВІДОМОГО ОБРАЗУ ЗА ТРЬОМА НОРМАМИ", DIM)
        cls = [l for l in self.labels() if l in self.refs and not self.refs[l].empty]
        if self.cur is None or self.cur.empty or not cls:
            f.text(VX0, y0 + 18, "ПОТРІБНІ ЕТАЛОНИ ТА НЕВІДОМИЙ ОБРАЗ", DIM)
        else:
            cols_x = [VX0, VX0 + 100, VX0 + 210, VX0 + 330]
            for x, t in zip(cols_x, ["КЛАС", "ЕВКЛІД", "ЧЕБИШЕВ", "МАНХЕТТЕН"]):
                f.text(x, y0 + 18, t, FG)
            f.hline(VX0, VX0 + 440, y0 + 30, (50, 50, 50))
            table = {l: {k: fn(self.cur.norm_v, self.refs[l].norm_v) for k, (_, fn) in core.DISTANCES.items()} for l in cls}
            best = {k: min(table, key=lambda l: table[l][k]) for k in core.DISTANCES}
            for i, l in enumerate(cls):
                yy = y0 + 38 + i * 15
                f.text(cols_x[0], yy, f"КЛАС {l}", FG)
                for x, k in zip(cols_x[1:], core.DISTANCES):
                    mine = best[k] == l
                    f.text(x, yy, f"{table[l][k]:.4f}" + (" <" if mine else ""), FG if mine else DIM)
        self.matrix_between(f, VX0 + 560, y0, cls if cls else [], {l: [self.refs[l].norm_v] for l in cls})

    def matrix_between(self, f, x, y, cls, members):
        f.text(x, y, "ВІДСТАНЬ МІЖ КЛАСАМИ D(X1,X2) · " + core.DISTANCES[self.metric][0], DIM)
        if len(cls) < 2:
            f.text(x, y + 18, "ПОТРІБНО 2 КЛАСИ І БІЛЬШЕ", DIM)
            return
        fn = core.DISTANCES[self.metric][1]
        cls = cls[:6]
        for j, l in enumerate(cls):
            f.text(x + 84 + j * 56, y + 18, l, FG, anchor="c")
        for i, a in enumerate(cls):
            yy = y + 34 + i * 16
            f.text(x, yy, f"КЛАС {a}", FG)
            for j, b in enumerate(cls):
                v = "—" if a == b else f"{core.class_to_class(members[a], members[b], fn):.4f}"
                f.text(x + 84 + j * 56, yy, v, DIM, anchor="c")

    def table_clusters(self, f):
        clus = self.clf.clusters
        f.text(VX0, 80, "СТАТИСТИКА КЛАСТЕРІВ (ОНОВЛЮЄТЬСЯ ПІСЛЯ КОЖНОГО ЗРАЗКА)", DIM)
        if not clus:
            f.text(VX0, 110, "МОДЕЛЬ НЕ НАВЧЕНА: F — ПАПКА, A — ДОДАТИ ФАЙЛИ, ПРОБІЛ — ПУСК", DIM)
            return
        xs = [VX0, VX0 + 130, VX0 + 200, VX0 + 340, VX0 + 480, VX0 + 640]
        for x, t in zip(xs, ["КЛАС", "N", "ЦЕНТР X1", "СКВ", "ШИРИНА", "МІН - МАКС X1"]):
            f.text(x, 100, t, FG)
        f.hline(VX0, VR, 113, (50, 50, 50))
        d = self.decision
        for i, l in enumerate(sorted(clus, key=core.natural_key)):
            k = clus[l]
            y = 120 + i * 18
            win = bool(d and d.winner == l)
            f.marker(self.mk(l), xs[0] - 12, y + 3, 3, FG if win else DIM, fill=win)
            col = FG if win else DIM
            f.text(xs[0], y, f"КЛАС {l}", col)
            f.text(xs[1], y, f"{k.n}", col)
            f.text(xs[2], y, f"{k.mean[0]:.4f}", col)
            f.text(xs[3], y, f"{k.spread:.4f}", col)
            f.text(xs[4], y, f"{k.width:.4f}", col)
            f.text(xs[5], y, f"{k.lo[0]:.3f} – {k.hi[0]:.3f}", col)
        yb = 120 + len(clus) * 18 + 50
        show = d.winner if (d and d.winner in clus) else (self.sel if self.sel in clus else sorted(clus, key=core.natural_key)[0])
        k = clus[show]
        f.text(VX0, yb - 18, f"ОРТОГОНАЛЬНА ОБЛАСТЬ КЛАСУ {show}: [МІН; МАКС] ПО КОЖНІЙ КООРДИНАТІ, ТОЧКА — НЕВІДОМИЙ", DIM)
        h, n = 230, len(k.lo)
        vm = float(max(k.hi.max(), self.cur.norm_v.max() if self.cur and not self.cur.empty else 0)) or 1.0
        bw = VW / n
        f.rect(VX0 - 1, yb - 1, VX0 + VW, yb + h, (40, 40, 40))
        for i in range(n):
            x1, x2 = int(VX0 + i * bw) + 2, int(VX0 + (i + 1) * bw) - 2
            y1, y2 = int(yb + h - 1 - (h - 2) * k.hi[i] / vm), int(yb + h - 1 - (h - 2) * k.lo[i] / vm)
            f.d.rectangle([x1, y1, max(x1, x2), max(y1, y2)], fill=(110, 110, 110))
            f.hline(x1, max(x1, x2), int(yb + h - 1 - (h - 2) * k.mean[i] / vm), FG)
            if self.cur is not None and not self.cur.empty:
                yy = int(yb + h - 1 - (h - 2) * self.cur.norm_v[i] / vm)
                inside = k.lo[i] - 1e-12 <= self.cur.norm_v[i] <= k.hi[i] + 1e-12
                f.marker(0 if inside else 4, (x1 + x2) // 2, yy, 3, FG, fill=inside)
            if (i + 1) % max(1, math.ceil(18 / bw)) == 0:
                f.text((x1 + x2) // 2, yb + h + 4, str(i + 1), FAINT, anchor="c")
        self.matrix_between(f, VX0, yb + h + 36, [l for l in sorted(clus, key=core.natural_key) if clus[l].n],
                            {l: clus[l].members for l in clus})
