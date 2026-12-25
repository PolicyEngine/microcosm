"""Weights nearest the start that meet a list of rows as well as they can. One answer for each closeness; no steps, no path."""

import time

import numpy as np
from scipy.optimize import minimize


class Near:
    """min over w of  sum_i a_i min(|A_i w - T_i| / S_i, 1) + lam * KL(w | w0) / W,  with sum w = W and w <= cap * w0.

    Solved through its dual (one bounded number a row). The gap between the two sides proves how close the answer is.
    A row 100% or more off has no pull (the "min"), so such rows are left out and looked at again after each stage."""

    def __init__(self, A, At, squares):
        self.A, self.At, self.squares = A, At, squares

    def shares(self, q, p0, cap):
        top, lc = q.max(), np.log(cap)
        lp = np.log(p0) + (q - top)
        peak = lp.max()
        m = peak + np.log(np.exp(lp - peak).sum())
        for _ in range(12):
            over = q - top - m > lc
            if not over.any():
                break
            rest = lp[~over]
            peak = rest.max()
            new = peak + np.log(np.exp(rest - peak).sum()) - np.log1p(-cap * p0[over].sum())
            if abs(new - m) < 1e-13:
                break
            m = new
        else:  # many homes at the cap: find them all at once, in order
            o = np.argsort(-q, kind="stable")
            tail = np.logaddexp.accumulate(lp[o][::-1])[::-1]
            before = cap * np.r_[0.0, np.cumsum(p0[o])[:-1]]
            free = before < 1 - 1e-12
            level = np.where(free, tail - np.log1p(-np.where(free, before, 0)), np.inf)
            m = level[np.argmax((q[o] - top - level <= lc) | ~free)]
        x = np.minimum(q - top - m, lc)
        p = p0 * np.exp(x)
        if not abs(p.sum() - 1) < 1e-6:
            raise ValueError(f"shares add to {p.sum()}")
        return p, x

    def __call__(self, T, S, a, w0, stages, cap=5.0, evals=1500, stop=1e-5, watch=None):
        W = w0.sum()
        p0, a = w0 / W, a / a.sum()
        k = a / S
        h = np.sqrt(self.squares * W) * k
        h = np.maximum(h, 1e-3 * np.median(h[a > 0]))
        off = lambda w: np.abs(self.A @ w - T) / S
        live = (a > 0) & (off(w0) < 1) | (a > 0) & (T > 0) & (S == T)  # a row far over its target may still be pulled down
        z, out, w = np.zeros(len(T)), {}, w0
        for n, lam in enumerate(stages):
            for turn in range(3 if n == len(stages) - 1 else 1):
                t, seen = time.time(), {"evals": 0, "path": []}

                def f(u):
                    z = u / h
                    p, x = self.shares(-(W / lam) * (self.At @ (k * z)), p0, cap)
                    ra = k * (self.A @ (p * W) - T)
                    kl = float(p @ x)
                    seen.update(evals=seen["evals"] + 1, gap=float((np.abs(ra) - z * ra)[live].sum()), kl=kl, w=p * W)
                    return -(float(z @ ra) + lam * kl), -ra / h

                def look(*_):
                    if seen["evals"] // 100 > len(seen["path"]):
                        seen["path"].append([seen["evals"], seen["gap"]] + (watch(seen["w"]) if watch else []))
                    if seen["gap"] < stop:
                        raise StopIteration

                edge = np.where(live, h, 0.0)
                r = minimize(f, np.clip(z * h, -edge, edge), jac=True, method="L-BFGS-B", bounds=np.stack([-edge, edge], 1), callback=look, options={"maxcor": 30, "maxfun": evals, "maxiter": evals, "ftol": 1e-15, "gtol": 0.0, "maxls": 40})
                z = r.x / h
                f(r.x)
                w = seen["w"]
                now = (a > 0) & (off(w) < 1)
                moved = int((now != live).sum())
                out[lam] = {"w": w, "gap": seen["gap"], "kl": seen["kl"], "evals": seen["evals"], "path": seen["path"], "rows moved": moved, "live": int(live.sum()), "note": str(r.message)[:60], "turns": turn + 1, "seconds": time.time() - t}
                live = now
                if not moved:
                    break
        return out
