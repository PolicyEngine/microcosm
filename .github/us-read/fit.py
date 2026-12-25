"""The first way to weight the homes: steps down the loss."""

import numpy as np

CAP = 1.0


class Fit:
    """Adam on log weights, one total held by construction, a cap of so many times the start."""

    def __init__(self, M, T, C, S, w0, cap=5.0):
        self.M, self.T, self.C, self.S, self.w0, self.cap = M, T.astype(np.float32), C, S.astype(np.float32), w0, cap

    def __call__(self, on, inside, steps, recipe=False):
        A = self.M[on]
        w0, total = self.w0, self.w0.sum()
        if inside is not None:
            A, w0 = A[:, inside], w0[inside]
            w0 = w0 * (total / w0.sum())
        A = A.tocsr().astype(np.float32)
        At = A.T.tocsr()
        T, S, c = self.T[on], self.S[on], (self.C[on] / self.C[on].sum()).astype(np.float32)
        u = np.log(w0).astype(np.float32)
        top = np.log(self.cap * w0).astype(np.float32)
        m, v, path = np.zeros_like(u), np.zeros_like(u), []
        one = np.float32(total)
        for i in range(1, steps + 1):
            w = np.exp(u)
            r = (A @ w - T) / S
            if i % max(steps // 12, 1) == 1 or i == steps:
                path.append(float((np.minimum(np.abs(r), CAP) * c).sum()))
            s = np.where(np.abs(r) <= CAP, np.sign(r), 0).astype(np.float32)
            g = At @ (s * c / S)
            g = g * w if recipe else (g - (g @ w) / one) * w
            m = np.float32(0.9) * m + np.float32(0.1) * g
            v = np.float32(0.999) * v + np.float32(0.001) * g * g
            u = u - np.float32(0.02) * (m / np.float32(1 - 0.9**i)) / (np.sqrt(v / np.float32(1 - 0.999**i)) + np.float32(1e-8))
            u = np.minimum(u, top)
            for _ in range(1 if recipe else 3):
                u = np.minimum(u + np.float32(np.log(total / np.exp(u).sum(dtype=np.float64))), top)
        w = np.minimum(np.exp(u.astype(float)), self.cap * w0)
        for _ in range(50):
            d = total / w.sum()
            w = np.minimum(w * d, self.cap * w0)
            if abs(d - 1) < 1e-9:
                break
        if inside is not None:
            whole = np.zeros(len(self.w0))
            whole[inside] = w
            w = whole
        return w, path
