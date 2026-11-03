"""MSI-ARX via EM with lagged y as exog, optional TVTP, robust SEs, bound checks (F2, F3).

Model (k regimes, S_t a first-order Markov chain):

    y_t = x_s,t' b_{S_t} + x_c,t' c + e_t,   e_t ~ N(0, sigma2_{S_t})

x_s holds the switching columns (intercept and fossil generation G_t, whose regime slope is the
impact MEF); x_c holds everything common across regimes (lags of y and G, controls, seasonal
dummies). Lags enter as regressors, so the filter has k states, not k^(p+1) (finding F2).

Transitions are constant, P[i, j] = P(S_t = i | S_{t-1} = j), or time-varying (TVTP), where z_t is already
lagged by the caller. For k = 2, p_jj,t = logistic(c_j + d_j z_t). For k >= 3, a multinomial logit for each
origin j with staying as the reference: P(S_t = i | S_{t-1} = j) = exp(c_ij + d_ij z_t) / (1 + sum_{l != j}
exp(c_lj + d_lj z_t)) for i != j, so each origin has k - 1 (intercept, slope) pairs.

Estimation: EM with closed-form M-steps (weighted least squares; weighted (multinomial) logit for TVTP) from
random starts, then L-BFGS on the exact log-likelihood using the analytic gradient (Fisher
identity). Standard errors: Hessian by central differences of the analytic gradient; the robust
covariance is H^-1 S H^-1 with S the Newey-West HAC of the smoothed per-hour scores.
The initial regime distribution is the ergodic one implied by the (first) transition matrix.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.special import expit
from statsmodels.tsa.regime_switching.markov_switching import cy_hamilton_filter_log, cy_kim_smoother_log

SEASON = {12: "win", 1: "win", 2: "win", 3: "spr", 4: "spr", 5: "spr",
          6: "sum", 7: "sum", 8: "sum", 9: "aut", 10: "aut", 11: "aut"}
LOG2PI = np.log(2 * np.pi)


# ----------------------------------------------------------------------------------------------
# Design
# ----------------------------------------------------------------------------------------------
@dataclass
class Design:
    y: np.ndarray
    Xs: np.ndarray
    Xc: np.ndarray
    names_s: list
    names_c: list
    index: pd.DatetimeIndex
    z: np.ndarray = None
    slope: str = "G"
    scale: float = 1e3
    info: dict = field(default_factory=dict)


def seasonal_dummies(df):
    """Hour-by-season (hour 0 dropped in each season), month (Jan dropped), day of week (Mon dropped)."""
    hs = pd.get_dummies(df["month"].map(SEASON) + "_h" + df["hour"].astype(str).str.zfill(2), dtype=float)
    hs = hs[[c for c in hs if not c.endswith("_h00")]]
    m = pd.get_dummies(df["month"], prefix="m", dtype=float).drop(columns="m_1")
    dw = pd.get_dummies(df["dow"], prefix="dow", dtype=float).drop(columns="dow_0")
    return pd.concat([hs, m, dw], axis=1)


FORMS = ("ecm", "levels", "v1")


def daily_dummies(df):
    """Month (Jan dropped) and day of week (Mon dropped), for daily data."""
    m = pd.get_dummies(df["month"], prefix="m", dtype=float).drop(columns="m_1")
    dw = pd.get_dummies(df["dow"], prefix="dow", dtype=float).drop(columns="dow_0")
    return pd.concat([m, dw], axis=1)


def build_design(df, regressor="gen_cg", y="emissions", lags=(1, 2, 24), form="ecm",
                 controls=("gen_oil", "gen_ren"), z=None, scale=1e3, dummies=seasonal_dummies):
    """Design matrices for the MSI-ARX of Eq. (observation).

    form:
      "ecm"    (baseline) y_t = mu_S + beta_S dG_t + sum_j lambda_j G_{t-j} + sum_j phi_j y_{t-j} + ...
               The switching slope is on the hourly change dG_t = G_t - G_{t-1}, i.e. the impact MEF.
               With one regime it is the same model as "levels" (G_t = dG_t + G_{t-1}).
      "levels" y_t = mu_S + beta_S G_t + sum_j lambda_j G_{t-j} + ...: a regime switch shifts the
               fitted level by (beta_1 - beta_0) G_t, so regimes are not pure slope regimes.
      "v1"     lags of y only, as in the v1 text; its impact slope falls below theta_gas.
    Units are rescaled by `scale` (t -> kt, MWh -> GWh), which leaves the MEF in t/MWh.
    z: optional TVTP driver aligned to df.index (already lagged).
    dummies: function of df returning the seasonal indicators (daily data: daily_dummies).
    """
    if form not in FORMS:
        raise ValueError(f"form must be one of {FORMS}")
    yy = df[y] / scale
    G = df[regressor] / scale
    Xc = {f"y_l{j}": yy.shift(j) for j in lags}
    if form != "v1":
        Xc.update({f"G_l{j}": G.shift(j) for j in lags})
    Xc.update({c: df[c] / scale for c in controls if df[c].abs().sum() > 0})   # e.g. ERCO has no oil
    Xc = pd.concat([pd.DataFrame(Xc), dummies(df)], axis=1)
    slope = "dG" if form == "ecm" else "G"
    Xs = pd.DataFrame({"const": 1.0, slope: G.diff() if form == "ecm" else G})
    keep = (Xc.notna().all(axis=1) & Xs.notna().all(axis=1)).to_numpy()
    if z is not None:
        z = np.asarray(z, dtype=float)
        keep = keep & np.isfinite(z)
        z = z[keep]
    return Design(y=yy.to_numpy()[keep], Xs=Xs.to_numpy()[keep], Xc=Xc.to_numpy()[keep],
                  names_s=list(Xs), names_c=list(Xc), index=df.index[keep], z=z, slope=slope, scale=scale,
                  info={"regressor": regressor, "lags": list(lags), "form": form, "controls": list(controls)})


# ----------------------------------------------------------------------------------------------
# Parameters
# ----------------------------------------------------------------------------------------------
@dataclass
class Params:
    b: np.ndarray            # (k, ps)
    c: np.ndarray            # (pc,)
    sigma2: np.ndarray       # (k,)
    P: np.ndarray = None     # (k, k) constant transitions, columns sum to one
    tv: np.ndarray = None    # TVTP: (2, nz) stay logits [[c_0, d_0], [c_1, d_1]] for k = 2; (k, k-1, nz) leave logits for k >= 3

    def copy(self):
        return Params(self.b.copy(), self.c.copy(), self.sigma2.copy(),
                      None if self.P is None else self.P.copy(), None if self.tv is None else self.tv.copy())


def _ergodic(P):
    k = P.shape[0]
    A = np.vstack([np.eye(k) - P, np.ones(k)])
    return np.linalg.lstsq(A, np.r_[np.zeros(k), 1.0], rcond=None)[0].clip(1e-12, 1)


class MSARX:
    def __init__(self, design, k=2, switching_variance=False, tvtp=False):
        if tvtp and design.z is None:
            raise ValueError("TVTP needs design.z")
        self.d, self.k, self.sv, self.tvtp = design, k, switching_variance, tvtp
        self.T = len(design.y)
        self.ps, self.pc = design.Xs.shape[1], design.Xc.shape[1]
        self._XcXc = design.Xc.T @ design.Xc
        self._Xcy = design.Xc.T @ design.y
        # TVTP drivers: z is (T,) or (T, m); the logit of staying in regime j is tv[j] @ (1, z_t)
        self._Z = None if design.z is None else np.column_stack([np.ones(self.T), np.reshape(design.z, (self.T, -1))])
        self.nz = 0 if self._Z is None else self._Z.shape[1]

    # ---- likelihood pieces ----
    def dests(self, j):
        """Destinations i != j of origin j, in the order of the rows of tv[j] (k >= 3 TVTP)."""
        return [i for i in range(self.k) if i != j]

    def _mlogit_P(self, tv, Z):
        """(k, k, n) transition matrices of the k >= 3 TVTP at the driver rows Z (n, nz)."""
        k, n = self.k, Z.shape[0]
        eta = np.einsum("jmq,tq->jmt", tv, Z)                      # (k, k-1, n) leave logits
        mx = np.maximum(eta.max(1), 0.0)                           # (k, n), for stability
        ex, e0 = np.exp(eta - mx[:, None, :]), np.exp(-mx)
        den = e0 + ex.sum(1)
        P = np.empty((k, k, n))
        for j in range(k):
            P[j, j] = e0[j] / den[j]
            for m, i in enumerate(self.dests(j)):
                P[i, j] = ex[j, m] / den[j]
        return P

    def transition(self, p):
        """(k, k, T) for TVTP, (k, k, 1) otherwise."""
        if not self.tvtp:
            return p.P[:, :, None]
        if self.k > 2:
            return self._mlogit_P(p.tv, self._Z)
        stay = expit(self._Z @ p.tv.T).T              # (2, T)
        P = np.empty((2, 2, self.T))
        P[0, 0], P[1, 0] = stay[0], 1 - stay[0]
        P[1, 1], P[0, 1] = stay[1], 1 - stay[1]
        return P

    def transition_at(self, p, zrow):
        """(k, k) transition matrix at one driver row zrow = (1, z, ...) (TVTP) or the constant matrix."""
        if not self.tvtp:
            return p.P
        if self.k > 2:
            return self._mlogit_P(p.tv, np.atleast_2d(zrow))[:, :, 0]
        stay = expit(p.tv @ zrow)
        return np.array([[stay[0], 1 - stay[1]], [1 - stay[0], stay[1]]])

    def residuals(self, p):
        common = self.d.Xc @ p.c
        return self.d.y[None, :] - common[None, :] - p.b @ self.d.Xs.T     # (k, T)

    def e_step(self, p):
        e = self.residuals(p)
        s2 = p.sigma2[:, None]
        cll = -0.5 * (LOG2PI + np.log(s2) + e ** 2 / s2)
        Pt = self.transition(p)
        init = _ergodic(Pt[:, :, 0])
        out = cy_hamilton_filter_log(init, Pt, cll, 0)
        filt, pred = out[0], out[1]
        smarg = cy_kim_smoother_log(Pt, out[4], out[5])[1]
        Pn = Pt if Pt.shape[2] == 1 else Pt[:, :, 1:]
        pair = Pn * filt[None, :, :-1] * (smarg[:, 1:] / np.maximum(pred[:, 1:], 1e-300))[:, None, :]
        return {"llf": float(out[2].sum()), "llf_t": out[2], "smoothed": smarg, "filtered": filt,
                "predicted": pred, "pair": pair, "e": e, "P": Pt}

    def loglike(self, p):
        return self.e_step(p)["llf"]

    # ---- M-step ----
    def m_step(self, p, es):
        k, ps, pc, X, Xc, y = self.k, self.ps, self.pc, self.d.Xs, self.d.Xc, self.d.y
        xi = es["smoothed"]
        w = xi / p.sigma2[:, None] if self.sv else xi          # common variance cancels
        n = k * ps + pc
        A, r = np.zeros((n, n)), np.zeros(n)
        for j in range(k):
            sl = slice(j * ps, (j + 1) * ps)
            Xw = X * w[j][:, None]
            A[sl, sl] = Xw.T @ X
            A[sl, k * ps:] = Xw.T @ Xc
            A[k * ps:, sl] = A[sl, k * ps:].T
            r[sl] = Xw.T @ y
        if self.sv:
            ws = w.sum(0)
            A[k * ps:, k * ps:] = (Xc * ws[:, None]).T @ Xc
            r[k * ps:] = Xc.T @ (ws * y)
        else:
            A[k * ps:, k * ps:] = self._XcXc
            r[k * ps:] = self._Xcy
        theta = np.linalg.solve(A, r)
        q = p.copy()
        q.b, q.c = theta[:k * ps].reshape(k, ps), theta[k * ps:]
        e2 = self.residuals(q) ** 2
        if self.sv:
            q.sigma2 = (xi * e2).sum(1) / xi.sum(1)
        else:
            q.sigma2 = np.full(k, (xi * e2).sum() / self.T)

        pair = es["pair"]
        if self.tvtp and k > 2:
            Z = self._Z[1:]
            for j in range(k):
                q.tv[j] = _weighted_mlogit(Z, pair[j, j], pair[self.dests(j), j], q.tv[j])
        elif self.tvtp:
            Z = self._Z[1:]
            for j in range(2):
                ws, wl = pair[j, j], pair[1 - j, j]
                q.tv[j] = _weighted_logit(Z, ws, wl, q.tv[j])
        else:
            num = pair.sum(2)
            q.P = (num / num.sum(0, keepdims=True)).clip(1e-8, 1)
            q.P /= q.P.sum(0, keepdims=True)
        return q

    def em(self, p, maxiter=500, tol=1e-7):
        llf_prev, hist = -np.inf, []
        for _ in range(maxiter):
            es = self.e_step(p)
            hist.append(es["llf"])
            if abs(es["llf"] - llf_prev) < tol * (1 + abs(llf_prev)):
                break
            llf_prev = es["llf"]
            p = self.m_step(p, es)
        return p, hist

    # ---- unconstrained vector, gradient (Fisher identity), per-hour scores ----
    def pack(self, p):
        parts = [p.b.ravel(), p.c, np.log(p.sigma2 if self.sv else p.sigma2[:1])]
        if self.tvtp:
            parts.append(p.tv.ravel())
        else:
            parts.append(self._eta(p.P))
        return np.concatenate(parts)

    def unpack(self, v):
        k, ps, pc = self.k, self.ps, self.pc
        i = 0
        b = v[i:i + k * ps].reshape(k, ps); i += k * ps
        c = v[i:i + pc]; i += pc
        ns = k if self.sv else 1
        s2 = np.exp(v[i:i + ns]); i += ns
        s2 = s2 if self.sv else np.full(k, s2[0])
        if self.tvtp:
            shape = (2, self.nz) if k == 2 else (k, k - 1, self.nz)
            return Params(b, c, s2, tv=v[i:i + int(np.prod(shape))].reshape(shape))
        return Params(b, c, s2, P=self._P_from_eta(v[i:]))

    def _eta(self, P):
        """Column j: eta_ij = log(P_ij / P_jj), i != j."""
        k = self.k
        return np.array([np.log(P[i, j] / P[j, j]) for j in range(k) for i in range(k) if i != j])

    def _P_from_eta(self, eta):
        k, P, it = self.k, np.zeros((self.k, self.k)), iter(eta)
        for j in range(k):
            col = np.array([0.0 if i == j else next(it) for i in range(k)])
            P[:, j] = np.exp(col - col.max()) / np.exp(col - col.max()).sum()
        return P

    def param_names(self):
        k = self.k
        names = [f"{n}[{j}]" for j in range(k) for n in self.d.names_s] + list(self.d.names_c)
        names += [f"log_sigma2[{j}]" for j in range(k)] if self.sv else ["log_sigma2"]
        if self.tvtp and k > 2:     # leave logits of origin j to destination i
            names += [n for j in range(k) for i in self.dests(j) for n in
                      [f"tv_c[{i}<-{j}]", f"tv_d[{i}<-{j}]"] + [f"tv_d{q}[{i}<-{j}]" for q in range(2, self.nz)]]
        elif self.tvtp:    # tv_d = first driver (gas price), tv_d2, tv_d3, ... = further drivers
            names += [n for j in range(2) for n in
                      [f"tv_c[{j}]", f"tv_d[{j}]"] + [f"tv_d{q}[{j}]" for q in range(2, self.nz)]]
        else:
            names += [f"eta[{i}<-{j}]" for j in range(k) for i in range(k) if i != j]
        return names

    def scores(self, p, es=None):
        """Per-hour smoothed scores (T, n_params); their sum is the exact gradient of the llf."""
        es = es or self.e_step(p)
        xi, e, k = es["smoothed"], es["e"], self.k
        X, Xc = self.d.Xs, self.d.Xc
        u = xi * e / p.sigma2[:, None]                                 # (k, T)
        cols = [X * u[j][:, None] for j in range(k)]
        cols.append(Xc * u.sum(0)[:, None])
        ds = xi * (-0.5 + 0.5 * e ** 2 / p.sigma2[:, None])            # d/dlog sigma2
        cols.append(ds.T if self.sv else ds.sum(0)[:, None])
        pair = es["pair"]
        tr = np.zeros((self.T, self._n_tr()))
        if self.tvtp and k > 2:
            Pt, col = es["P"][:, :, 1:], 0
            for j in range(k):
                tot = pair[:, j].sum(0)
                for i in self.dests(j):
                    g = pair[i, j] - tot * Pt[i, j]
                    tr[1:, col:col + self.nz] = g[:, None] * self._Z[1:]
                    col += self.nz
        elif self.tvtp:
            Pt = es["P"][:, :, 1:]
            for j in range(2):
                ws, wl, pst = pair[j, j], pair[1 - j, j], Pt[j, j]
                g = ws - (ws + wl) * pst
                tr[1:, j * self.nz:(j + 1) * self.nz] = g[:, None] * self._Z[1:]
        else:
            P, col = es["P"][:, :, 0], 0
            for j in range(k):
                tot = pair[:, j].sum(0)
                for i in range(k):
                    if i != j:
                        tr[1:, col] = pair[i, j] - P[i, j] * tot
                        col += 1
        cols.append(tr)
        return np.column_stack(cols)

    def _neg(self, v):
        with np.errstate(all="ignore"):
            try:
                es = self.e_step(self.unpack(v))
                g = self.scores(self.unpack(v), es).sum(0)
            except (FloatingPointError, np.linalg.LinAlgError, ValueError):
                return 1e300, np.zeros_like(v)
        if not (np.isfinite(es["llf"]) and np.all(np.isfinite(g))):
            return 1e300, np.zeros_like(v)
        return -es["llf"], -g

    def _n_tr(self):
        """Number of transition parameters."""
        if not self.tvtp:
            return self.k * (self.k - 1)
        return 2 * self.nz if self.k == 2 else self.k * (self.k - 1) * self.nz

    def _box(self):
        """L-BFGS-B box: coefficients free; log-variances and transition parameters kept finite."""
        n_coef = self.k * self.ps + self.pc
        n_var = self.k if self.sv else 1
        return [(None, None)] * n_coef + [(-15.0, 15.0)] * n_var + [(-30.0, 30.0)] * self._n_tr()

    def refine(self, p, maxiter=500):
        """Quasi-Newton refinement of an EM solution; kept only if it raises the likelihood."""
        v0 = self.pack(p)
        res = minimize(self._neg, v0, jac=True, method="L-BFGS-B", bounds=self._box(),
                       options={"maxiter": maxiter, "maxcor": 30, "ftol": 1e-13, "gtol": 1e-6})
        if res.fun < self._neg(v0)[0]:
            return self.unpack(res.x), res
        return p, res

    # ---- starts ----
    def start_from_ols(self, rng, bounds, kind):
        """Random start: either random regime slopes (intercepts keep the fit at mean G) or a
        random persistent regime path followed by one M-step."""
        k, d = self.k, self.d
        X = np.column_stack([d.Xs, d.Xc])
        theta, *_ = np.linalg.lstsq(X, d.y, rcond=None)
        s2 = np.mean((d.y - X @ theta) ** 2)
        ib = d.names_s.index(d.slope)
        Gbar = d.Xs[:, ib].mean()
        diag = rng.uniform(0.7, 0.995, k)
        P = np.full((k, k), 0.0)
        for j in range(k):
            P[:, j] = (1 - diag[j]) / max(k - 1, 1)
            P[j, j] = diag[j]
        p = Params(np.tile(theta[:self.ps], (k, 1)), theta[self.ps:].copy(), np.full(k, s2), P=P)
        if self.tvtp and k > 2:
            p.P, p.tv = None, np.zeros((k, k - 1, self.nz))
            p.tv[:, :, 0] = np.log((1 - diag) / (k - 1) / diag)[:, None]
        elif self.tvtp:
            p.P, p.tv = None, np.column_stack([np.log(diag / (1 - diag)), np.zeros((2, self.nz - 1))])
        if kind == "slopes":
            lo, hi = bounds
            betas = np.sort(rng.uniform(lo - 0.15, hi + 0.15, k))
            ic = d.names_s.index("const") if "const" in d.names_s else None   # None: common intercept
            for j in range(k):
                p.b[j, ib] = betas[j]
                if ic is not None:
                    p.b[j, ic] = theta[ic] - (betas[j] - theta[ib]) * Gbar
            if self.sv:
                p.sigma2 = s2 * rng.uniform(0.5, 1.5, k)
            return p
        # random persistent path -> soft assignment -> one M-step
        dur = rng.uniform(5, 300, k)
        s, path = rng.integers(k), np.empty(self.T, dtype=int)
        for t in range(self.T):
            if rng.random() < 1 / dur[s]:
                s = (s + rng.integers(1, k)) % k if k > 1 else s
            path[t] = s
        xi = np.full((k, self.T), 0.1 / max(k - 1, 1))
        xi[path, np.arange(self.T)] = 0.9
        pair = np.zeros((k, k, self.T - 1))
        pair[path[1:], path[:-1], np.arange(self.T - 1)] = 1.0
        return self.m_step(p, {"smoothed": xi, "pair": pair})

    def fit(self, bounds, n_starts=50, short_iter=30, n_best=4, em_iter=300, seed=0, n_jobs=-1,
            refine=True, verbose=True, extra_starts=()):
        """Random starts (+ extra_starts) -> short EM -> best n_best continued by EM and L-BFGS ->
        highest llf."""
        rng = np.random.default_rng(seed)
        seeds = rng.integers(0, 2 ** 31, n_starts)
        kinds = ["slopes" if i % 2 == 0 else "path" for i in range(n_starts)]

        def short(sd, kind, start=None):
            r = np.random.default_rng(sd)
            try:
                p0 = start if start is not None else self.start_from_ols(r, bounds, kind)
                p, h = self.em(p0, maxiter=short_iter)
                return h[-1], p
            except (np.linalg.LinAlgError, FloatingPointError, ValueError):
                return -np.inf, None

        jobs = [delayed(short)(s, kd) for s, kd in zip(seeds, kinds)]
        jobs += [delayed(short)(0, None, st) for st in extra_starts]
        with np.errstate(all="ignore"):
            cands = Parallel(n_jobs=n_jobs)(jobs)
        cands = sorted([c for c in cands if c[1] is not None and np.isfinite(c[0])], key=lambda c: -c[0])
        if not cands:
            raise RuntimeError("every start failed (singular design or non-finite likelihood)")
        if verbose:
            print(f"  short EM: {len(cands)} starts, best llf {cands[0][0]:.2f}, "
                  f"top {[round(c[0], 1) for c in cands[:n_best]]}")

        def long(p):
            p, h = self.em(p, maxiter=em_iter, tol=1e-10)
            if refine:
                p, _ = self.refine(p)
            return self.loglike(p), p

        finals = Parallel(n_jobs=min(n_best, len(cands)))(delayed(long)(c[1]) for c in cands[:n_best])
        llf, p = max(finals, key=lambda f: f[0])
        if verbose:
            print(f"  final llf {[round(f[0], 2) for f in finals]}")
        return self.results(self._order(p), n_starts=len(cands), finals=[f[0] for f in finals])

    def _order(self, p):
        """Relabel regimes by the slope on G (regime 0 = lowest MEF)."""
        ib = self.d.names_s.index(self.d.slope)
        o = np.argsort(p.b[:, ib])
        q = p.copy()
        q.b, q.sigma2 = p.b[o], p.sigma2[o]
        if self.tvtp and self.k > 2:      # new regime a is old regime o[a]
            q.tv = np.empty_like(p.tv)
            for b in range(self.k):
                old = self.dests(o[b])
                for m, a in enumerate(self.dests(b)):
                    q.tv[b, m] = p.tv[o[b], old.index(o[a])]
        elif self.tvtp:
            q.tv = p.tv[o]
        else:
            q.P = p.P[np.ix_(o, o)]
        return q

    # ---- inference ----
    def hessian(self, p, rel_step=1e-4):
        v = self.pack(p)
        n = len(v)
        H = np.zeros((n, n))
        for i in range(n):
            h = rel_step * max(1.0, abs(v[i]))
            vp, vm = v.copy(), v.copy()
            vp[i] += h
            vm[i] -= h
            gp = self.scores(self.unpack(vp)).sum(0)
            gm = self.scores(self.unpack(vm)).sum(0)
            H[:, i] = (gp - gm) / (2 * h)
        return (H + H.T) / 2

    def results(self, p, hac_lags=48, compute_se=True, **meta):
        return MSARXResults(self, p, hac_lags=hac_lags, compute_se=compute_se, **meta)


def subset_design(d, mask):
    """The rows of design d where mask is True (same columns, so parameters fitted on one apply to the other)."""
    mask = np.asarray(mask, dtype=bool)
    return Design(y=d.y[mask], Xs=d.Xs[mask], Xc=d.Xc[mask], names_s=d.names_s, names_c=d.names_c, index=d.index[mask],
                  z=None if d.z is None else np.asarray(d.z)[mask], slope=d.slope, scale=d.scale, info=dict(d.info))


def regime_probs(model, p):
    """Regime probabilities of model at parameters p, as DataFrames indexed by hour:
    smoothed xi_{t|T} (uses the whole sample), filtered xi_{t|t} and predicted xi_{t|t-1} (use only hours up to t
    and t-1). The predicted probabilities are the ones available when a decision for hour t is taken."""
    es = model.e_step(p)
    idx, cols = model.d.index, range(model.k)
    return {name: pd.DataFrame(es[name].T, index=idx, columns=cols) for name in ("smoothed", "filtered", "predicted")}


def _weighted_logit(Z, ws, wl, beta, n_newton=25):
    """Maximise sum ws*log(L) + wl*log(1-L), L = logistic(Z beta), by Newton steps."""
    n = ws + wl
    for _ in range(n_newton):
        L = expit(Z @ beta)
        g = Z.T @ (ws - n * L)
        H = (Z * (n * L * (1 - L))[:, None]).T @ Z
        step = np.linalg.solve(H + 1e-10 * np.eye(len(beta)), g)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-10:
            break
    return beta


def _weighted_mlogit(Z, w0, W, beta, n_newton=50):
    """Maximise sum_t [w0_t log P0_t + sum_m W_mt log P_mt], with P_m = exp(Z beta_m) / (1 + sum_l exp(Z beta_l))
    and P0 = 1 / (1 + ...), by Newton steps with step halving. Z (n, q), w0 (n,), W (M, n), beta (M, q)."""
    M, q = beta.shape
    n = w0 + W.sum(0)

    def obj(b):
        eta = b @ Z.T
        mx = np.maximum(eta.max(0), 0.0)
        return float((W * eta).sum() - (n * (mx + np.log(np.exp(-mx) + np.exp(eta - mx).sum(0)))).sum())

    f = obj(beta)
    for _ in range(n_newton):
        eta = beta @ Z.T
        mx = np.maximum(eta.max(0), 0.0)
        ex = np.exp(eta - mx)
        P = ex / (np.exp(-mx) + ex.sum(0))                         # (M, n)
        g = np.concatenate([Z.T @ (W[m] - n * P[m]) for m in range(M)])
        H = np.zeros((M * q, M * q))
        for m in range(M):
            for l in range(m, M):
                w = n * P[m] * ((m == l) - P[l])
                H[m * q:(m + 1) * q, l * q:(l + 1) * q] = (Z * w[:, None]).T @ Z
                H[l * q:(l + 1) * q, m * q:(m + 1) * q] = H[m * q:(m + 1) * q, l * q:(l + 1) * q].T
        step = np.linalg.solve(H + 1e-10 * np.eye(M * q), g).reshape(M, q)
        t = 1.0
        while t > 1e-6:
            cand = beta + t * step
            fc = obj(cand)
            if fc >= f - 1e-12:
                break
            t /= 2
        if t <= 1e-6:
            break
        beta, f = cand, fc
        if np.max(np.abs(t * step)) < 1e-10:
            break
    return beta


def hac(S, lags):
    """Newey-West (Bartlett) long-run covariance of the rows of S."""
    S = S - S.mean(0)
    V = S.T @ S
    for l in range(1, lags + 1):
        G = S[l:].T @ S[:-l]
        V += (1 - l / (lags + 1)) * (G + G.T)
    return V


# ----------------------------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------------------------
class MSARXResults:
    def __init__(self, model, p, hac_lags=48, compute_se=True, **meta):
        self.model, self.params, self.meta = model, p, meta
        d, k = model.d, model.k
        es = model.e_step(p)
        self.llf = es["llf"]
        self.nobs = model.T
        self.k = k
        self.names = model.param_names()
        self.n_params = len(self.names)
        self.aic = -2 * self.llf + 2 * self.n_params
        self.bic = -2 * self.llf + np.log(self.nobs) * self.n_params
        self.smoothed = pd.DataFrame(es["smoothed"].T, index=d.index, columns=range(k))
        self.filtered = pd.DataFrame(es["filtered"].T, index=d.index, columns=range(k))
        self.transition = es["P"]
        ib = d.names_s.index(d.slope)
        self.mef = p.b[:, ib].copy()
        self.vector = model.pack(p)
        self.se_robust = self.se_conv = None
        self.cov_robust = None
        if compute_se:
            H = model.hessian(p)
            Hinv = np.linalg.inv(H)
            S = hac(model.scores(p, es), hac_lags)
            self.cov_conv = -Hinv
            self.cov_robust = Hinv @ S @ Hinv
            self.se_conv = np.sqrt(np.clip(np.diag(self.cov_conv), 0, None))
            self.se_robust = np.sqrt(np.clip(np.diag(self.cov_robust), 0, None))
            self.hessian_neg_def = bool(np.all(np.linalg.eigvalsh(H) < 0))

    # ---- summaries ----
    def table(self):
        t = pd.DataFrame({"param": self.names, "value": self.vector})
        if self.se_robust is not None:
            t["se_robust"], t["se_conv"] = self.se_robust, self.se_conv
            t["t_robust"] = t["value"] / t["se_robust"]
        return t

    def mef_se(self, robust=True):
        if self.se_robust is None:
            return np.full(self.k, np.nan)
        se = self.se_robust if robust else self.se_conv
        return np.array([se[self.names.index(f"{self.model.d.slope}[{j}]")] for j in range(self.k)])

    def expected_duration(self, z=None):
        """1 / (1 - p_jj); for TVTP at the sample means of the drivers, with the first driver
        (the gas price) set to z if given."""
        if self.model.tvtp:
            zbar = self.model._Z.mean(0)
            if z is not None:
                zbar[1] = z
            stay = np.diag(self.model.transition_at(self.params, zbar))
        else:
            stay = np.diag(self.params.P)
        return 1 / (1 - stay)

    def ergodic_shares(self, z=None):
        """Long-run regime shares implied by the transition matrix (TVTP: at the driver means, the first driver set to z)."""
        if self.model.tvtp:
            zbar = self.model._Z.mean(0)
            if z is not None:
                zbar[1] = z
            return _ergodic(self.model.transition_at(self.params, zbar))
        return _ergodic(self.params.P)

    def rcm(self):
        """Regime classification measure (Ang & Bekaert 2002): 0 = sharp, 100 = uninformative.
        k^k normalises the product of the k probabilities, whose maximum is k^-k (= 400 p(1-p) for k = 2)."""
        k = self.k
        return 100 * k ** k * np.mean(np.prod(self.smoothed.to_numpy(), axis=1)) if k > 1 else 0.0

    def rmm(self):
        """Regime misclassification measure: the expected share of hours assigned to the wrong regime when
        each hour goes to its most probable regime, 1 - mean_t max_k xi_{k,t|T}, scaled by its maximum
        1 - 1/k to run from 0 (every hour certain) to 100 (uniform probabilities), like the RCM."""
        k = self.k
        return 100 * (1 - self.smoothed.to_numpy().max(axis=1).mean()) / (1 - 1 / k) if k > 1 else 0.0

    def check_bounds(self, theta_gas, theta_coal, tol=0.0):
        return [(theta_gas - tol) <= b <= (theta_coal + tol) for b in self.mef]

    def mef_cov(self, robust=True):
        """Covariance of the regime MEFs (k x k)."""
        cov = self.cov_robust if robust else self.cov_conv
        if cov is None:
            return np.full((self.k, self.k), np.nan)
        idx = [self.names.index(f"{self.model.d.slope}[{j}]") for j in range(self.k)]
        return cov[np.ix_(idx, idx)]

    def to_dict(self):
        """Compact, picklable summary (no design matrices)."""
        m = self.model
        return {"k": self.k, "tvtp": m.tvtp, "switching_variance": m.sv, "info": m.d.info,
                "llf": self.llf, "aic": self.aic, "bic": self.bic, "nobs": self.nobs, "n_params": self.n_params,
                "names": self.names, "vector": self.vector, "se_robust": self.se_robust, "se_conv": self.se_conv,
                "mef": self.mef, "mef_cov": self.mef_cov(), "sigma2": self.params.sigma2,
                "P": self.params.P, "tv": self.params.tv, "duration": self.expected_duration(),
                "rcm": self.rcm(), "smoothed": self.smoothed, "filtered": self.filtered,
                "z": None if m.d.z is None else (pd.Series(m.d.z, index=m.d.index) if np.ndim(m.d.z) == 1
                                                 else pd.DataFrame(m.d.z, index=m.d.index)),
                "hessian_neg_def": getattr(self, "hessian_neg_def", None), "meta": self.meta}

    def summary(self, theta_gas=None, theta_coal=None):
        d = self.model.d
        lines = [f"MSARX k={self.k} {'MSIH' if self.model.sv else 'MSI'}{' TVTP' if self.model.tvtp else ''}"
                 f" | regressor {d.info['regressor']} | form {d.info['form']} | T={self.nobs}",
                 f"llf {self.llf:.2f}  AIC {self.aic:.1f}  BIC {self.bic:.1f}  params {self.n_params}"]
        se = self.mef_se()
        for j in range(self.k):
            row = f"  regime {j}: MEF {self.mef[j]:.4f} (se {se[j]:.4f})  dur {self.expected_duration()[j]:.1f} h" \
                  f"  share {self.smoothed[j].mean():.3f}  sigma {np.sqrt(self.params.sigma2[j]):.3f}"
            if theta_gas is not None:
                row += f"  s_k {(self.mef[j] - theta_gas) / (theta_coal - theta_gas):.3f}"
            lines.append(row)
        if self.model.tvtp and self.k > 2:
            tv = self.params.tv
            lines.append(f"  TVTP leave logits (origin j, destinations i != j): c={tv[:, :, 0].round(3).tolist()} "
                         f"d={tv[:, :, 1].round(3).tolist()}")
        elif self.model.tvtp:
            tv = self.params.tv
            lines.append(f"  TVTP stay logit: c={tv[:, 0].round(3)} d={tv[:, 1].round(3)}")
        lines.append(f"  RCM {self.rcm():.1f}" + (f"  Hessian neg. def.: {self.hessian_neg_def}" if self.se_robust is not None else ""))
        return "\n".join(lines)


def fit_linear(design):
    """One-regime ARX by OLS (= Gaussian ML). Returns llf, params, resid, n_params."""
    X = np.column_stack([design.Xs, design.Xc])
    theta, *_ = np.linalg.lstsq(X, design.y, rcond=None)
    e = design.y - X @ theta
    s2 = np.mean(e ** 2)
    T = len(e)
    llf = -0.5 * T * (LOG2PI + np.log(s2) + 1)
    names = list(design.names_s) + list(design.names_c)
    return {"llf": llf, "params": pd.Series(theta, index=names), "sigma2": s2, "resid": e,
            "n_params": len(theta) + 1, "bic": -2 * llf + np.log(T) * (len(theta) + 1),
            "aic": -2 * llf + 2 * (len(theta) + 1)}
