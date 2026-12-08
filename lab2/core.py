import numpy as np
from PIL import Image, ImageFilter

G, CELL = 8, 8
N = G * G


def features(img):
    a = np.asarray(img.convert("L").filter(ImageFilter.MedianFilter(3)), float) # noise clear
    bg = np.median(np.r_[a[0], a[-1], a[:, 0], a[:, -1]])
    ink = np.abs(a - bg) > 60
    ys, xs = np.where(ink)
    if not len(ys):
        return np.zeros(N, int)
    ink = ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = ink.shape
    s = max(h, w)
    sq = np.zeros((s, s), np.uint8)
    sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = ink * 255
    m = np.asarray(Image.fromarray(sq).resize((G * CELL, G * CELL), Image.BILINEAR)) > 40
    return m.reshape(G, CELL, G, CELL).sum(axis=(1, 3)).ravel()


def norm01(a):
    return np.asarray(a, float) / CELL ** 2


def bipolar(xn):
    return np.where(xn > xn.mean(), 1, -1)


def centered(a):
    a = np.asarray(a, float)
    r = a.max() - a.min()
    return 2 * (a - a.min()) / (r or 1) - 1


class Perceptron:
    # y = f(sum(w*x) - b), f(s) = +1 ? s > 0 : -1.
    def __init__(self, n=N, r=0.1, w0=None, b0=None, seed=None):
        rng = np.random.default_rng(seed)
        self.r = r
        self.w = np.full(n, w0, float) if w0 is not None else rng.uniform(0, 1, n)
        self.b = b0 if b0 is not None else float(rng.uniform(0, 1))

    def net(self, x):
        return float(self.w @ x - self.b)

    def predict(self, x):
        s = self.net(x)
        return (1 if s > 0 else -1), s

    def correct(self, x, d):
        # w(t+1) = w(t) + r*(d-y)*x
        y, _ = self.predict(x)
        if y == d:
            return False
        self.w = self.w + self.r * (d - y) * x
        self.b -= self.r * (d - y)
        return True


class Hopfield:
    def __init__(self, X):
        X = np.asarray(X, float)
        # w_ij = sum_k x_i^k x_j^k
        self.W = X.T @ X
        np.fill_diagonal(self.W, 0)
        self.m, self.n = X.shape

    def energy(self, y):
        return float(-0.5 * y @ self.W @ y)

    def run(self, x, max_it=50):
        y = np.asarray(x, float).copy()
        hist, conv = [y.copy()], False
        for _ in range(max_it):
            # S_j = sum_i w_ij y_i
            s = self.W.T @ y
            ny = np.where(s > 0, 1, np.where(s < 0, -1, y))
            hist.append(ny.copy())
            if (ny == y).all():
                conv = True
                break
            y = ny
        return hist, conv


class Hamming:
    def __init__(self, X):
        X = np.asarray(X, float)
        self.m, self.n = X.shape
        self.W1 = X / 2
        self.b = self.n / 2
        self.eps = 0.9 / self.m

    def layer1(self, x):
        return self.W1 @ np.asarray(x, float) + self.b

    def run(self, x, max_it=500):
        # y_j <- F(y_j - eps * sum_{k!=j} y_k), F
        y1 = self.layer1(x)
        y, hist, conv = y1.copy(), [y1.copy()], False
        for _ in range(max_it):
            ny = np.clip(y - self.eps * (y.sum() - y), 0, None)
            hist.append(ny.copy())
            if np.allclose(ny, y):
                conv = True
                break
            y = ny
        pos = np.flatnonzero(hist[-1] > 1e-9)
        return y1, hist, conv, (int(pos[0]) if len(pos) == 1 else None)
