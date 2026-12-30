"""Forecasts, scores, the trading rule and the tests around them."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler

from .features import FEATURES


# ---------------- scores ----------------

def r2_os(y, yhat, bench) -> float:
    """Campbell and Thompson (2008): 1 - SSE of the forecast / SSE of the benchmark forecast."""
    y, yhat, bench = (np.asarray(a, float) for a in (y, yhat, bench))
    return float(1 - np.sum((y - yhat) ** 2) / np.sum((y - bench) ** 2))


def scores(y, yhat, train_mean: float) -> dict:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    hits = int(np.sum(np.sign(yhat) == np.sign(y)))
    n = int(len(y))
    constant_zero = bool(np.all(yhat == 0))       # a zero forecast has no direction, so no hit rate
    return {"n": n, "r2_zero": r2_os(y, yhat, np.zeros_like(y)), "r2_mean": r2_os(y, yhat, np.full_like(y, train_mean)),
            "mae": float(np.mean(np.abs(y - yhat))), "hit_rate": float("nan") if constant_zero else hits / n,
            "hit_p": float("nan") if constant_zero else float(stats.binomtest(hits, n, 0.5).pvalue), "corr": float(np.corrcoef(y, yhat)[0, 1])
            if np.std(yhat) > 0 else float("nan")}


# ---------------- models ----------------

class Model:
    """A forecaster fitted on z-scored features (training mean and sd), as in the first version."""

    def __init__(self, kind: str, **kw):
        self.kind, self.kw = kind, kw

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "Model":
        self.mean_ = float(np.mean(y))
        self.scaler = StandardScaler().fit(X[FEATURES])
        Z = self.scaler.transform(X[FEATURES])
        if self.kind == "ols":
            self.est = LinearRegression().fit(Z, y)
        elif self.kind == "ridge":
            self.est = Ridge(alpha=self.kw["alpha"]).fit(Z, y)
        elif self.kind == "forest":
            self.est = RandomForestRegressor(n_estimators=self.kw["n_estimators"], max_depth=self.kw["max_depth"],
                                             min_samples_leaf=self.kw["min_samples_leaf"],
                                             random_state=self.kw["seed"], n_jobs=-1).fit(Z, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.kind == "zero":
            return np.zeros(len(X))
        if self.kind == "mean":
            return np.full(len(X), self.mean_)
        return self.est.predict(self.scaler.transform(X[FEATURES]))

    @property
    def coefs(self) -> dict:
        return dict(zip(FEATURES, map(float, self.est.coef_))) if self.kind in ("ols", "ridge") else {}


def candidates(ext: dict) -> dict[str, Model]:
    m = ext["models"]
    out = {"zero": Model("zero"), "mean": Model("mean"), "ols": Model("ols")}
    for a in m["ridge"]["alphas"]:
        out[f"ridge_{a:g}"] = Model("ridge", alpha=a)
    f = m["forest"]
    for d in f["max_depth"]:
        out[f"forest_d{d}"] = Model("forest", n_estimators=f["n_estimators"], max_depth=d,
                                    min_samples_leaf=f["min_samples_leaf"], seed=f["seed"])
    return out


# ---------------- trading ----------------

def positions(yhat, threshold: float) -> np.ndarray:
    yhat = np.asarray(yhat, float)
    return np.where(yhat > threshold, 1.0, np.where(yhat < -threshold, -1.0, 0.0))


def strategy(y, pos, cost_bps: float = 0.0, size=None) -> np.ndarray:
    """Daily return of a position opened at 10:00 and closed at the close; cost on both sides of each trade."""
    y, pos = np.asarray(y, float), np.asarray(pos, float)
    w = pos if size is None else pos * np.asarray(size, float)
    return w * y - 2 * cost_bps / 1e4 * np.abs(w)


def vol_size(x2, median_train: float) -> np.ndarray:
    """The first report's overlay: full size on calm mornings, scaled down when X2 is above its training median."""
    return np.minimum(1.0, median_train / np.asarray(x2, float))


def summary(r) -> dict:
    r = np.asarray(r, float)
    sd = r.std(ddof=1)
    eq = np.cumprod(1 + r)
    return {"total": float(eq[-1] - 1), "mean_daily": float(r.mean()), "sd_daily": float(sd),
            "sharpe_annual": float(r.mean() / sd * np.sqrt(252)) if sd > 0 else float("nan"),
            "max_drawdown": float(np.min(eq / np.maximum.accumulate(eq) - 1)), "n_days": int(len(r))}


# ---------------- tests ----------------

def random_position_test(y, n_trades: int, target: float, draws: int, seed: int) -> dict:
    """Share of random strategies (n_trades random days, random side) whose total return is at least `target`."""
    y = np.asarray(y, float)
    rng = np.random.default_rng(seed)
    totals = np.empty(draws)
    for i in range(draws):
        pos = np.zeros(len(y))
        days = rng.choice(len(y), n_trades, replace=False)
        pos[days] = rng.choice([-1.0, 1.0], n_trades)
        totals[i] = np.prod(1 + pos * y) - 1
    return {"share_at_least": float(np.mean(totals >= target - 1e-12)), "p05": float(np.quantile(totals, 0.05)),
            "p95": float(np.quantile(totals, 0.95)), "median": float(np.median(totals))}


def hac_slope(y, x, lags: int) -> dict:
    """OLS of y on x with Newey-West standard errors."""
    import statsmodels.api as sm
    res = sm.OLS(np.asarray(y, float), sm.add_constant(np.asarray(x, float))).fit(cov_type="HAC",
                                                                                     cov_kwds={"maxlags": lags})
    return {"slope": float(res.params[1]), "t": float(res.tvalues[1]), "p": float(res.pvalues[1]),
            "r2": float(res.rsquared), "n": int(res.nobs)}


def shuffled_position_test(y, pos, cost_bps: float, draws: int, seed: int) -> dict:
    """Keep the strategy's own positions (same number of long, short and flat days) but put them on random days."""
    y, pos = np.asarray(y, float), np.asarray(pos, float)
    rng = np.random.default_rng(seed)
    actual = float(np.prod(1 + strategy(y, pos, cost_bps)) - 1)
    totals = np.array([np.prod(1 + strategy(y, rng.permutation(pos), cost_bps)) - 1 for _ in range(draws)])
    return {"actual": actual, "share_at_least": float(np.mean(totals >= actual - 1e-12)),
            "p05": float(np.quantile(totals, 0.05)), "p95": float(np.quantile(totals, 0.95))}


def permutation_importance(model: "Model", X: pd.DataFrame, y, seed: int, repeats: int = 20) -> dict:
    """Fall in out-of-sample R-squared against zero when one feature's values are shuffled across days."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    base = r2_os(y, model.predict(X), np.zeros_like(y))
    out = {}
    for f in FEATURES:
        drops = []
        for _ in range(repeats):
            Xs = X.copy()
            Xs[f] = rng.permutation(Xs[f].to_numpy())
            drops.append(base - r2_os(y, model.predict(Xs), np.zeros_like(y)))
        out[f] = float(np.mean(drops))
    return out
