"""Bradley-Terry ratings from raw pairwise battles, implemented from scratch.

Model: P(i beats j) = p_i / (p_i + p_j). We fit p by the MM algorithm (Hunter, 2004):

    p_i  <-  W_i / sum_j  n_ij / (p_i + p_j)

where W_i = wins of i (a tie counts as half a win for both) and n_ij = battles between i and j.
Ratings are reported on the Elo scale: 400 * log10(p) + 1000 (only differences are meaningful).

Two implementations of the same update, to benchmark plain Python against NumPy:
``fit_loop`` touches one battle at a time; ``fit_vectorized`` works on the n x n count matrix.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SCORE = {"model_a": (1.0, 0.0), "model_b": (0.0, 1.0), "tie": (0.5, 0.5), "both_bad": (0.5, 0.5)}


def encode(battles: pd.DataFrame) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Battles -> (model names, index a, index b, score of a in {0, .5, 1})."""
    b = battles[battles["winner"].isin(SCORE)]
    models = sorted(set(b["model_a"]) | set(b["model_b"]))
    pos = {m: k for k, m in enumerate(models)}
    ia = b["model_a"].map(pos).to_numpy()
    ib = b["model_b"].map(pos).to_numpy()
    sa = b["winner"].map(lambda w: SCORE[w][0]).to_numpy()
    return models, ia, ib, sa


def _to_elo(p: np.ndarray) -> np.ndarray:
    r = 400 * np.log10(p)
    return r - r.mean() + 1000


# ------------------------------------------------------------------ pure Python
def fit_loop(ia, ib, sa, n_models: int, iters: int = 200, tol: float = 1e-8) -> np.ndarray:
    ia, ib, sa = list(ia), list(ib), list(sa)
    wins = [0.0] * n_models
    for a, b, s in zip(ia, ib, sa):
        wins[a] += s
        wins[b] += 1 - s
    p = [1.0] * n_models
    for _ in range(iters):
        denom = [0.0] * n_models
        for a, b in zip(ia, ib):
            inv = 1.0 / (p[a] + p[b])
            denom[a] += inv
            denom[b] += inv
        new = [w / d if d > 0 else 1.0 for w, d in zip(wins, denom)]
        g = sum(new) / n_models
        new = [x / g for x in new]
        delta = max(abs(x - y) for x, y in zip(new, p))
        p = new
        if delta < tol:
            break
    return _to_elo(np.array(p))


# ------------------------------------------------------------------ NumPy
def counts(ia, ib, sa, n_models: int, weights=None) -> tuple[np.ndarray, np.ndarray]:
    """Win vector W (n,) and symmetric battle-count matrix N (n, n)."""
    w = np.ones(len(ia)) if weights is None else weights
    W = np.bincount(ia, w * sa, n_models) + np.bincount(ib, w * (1 - sa), n_models)
    N = np.zeros((n_models, n_models))
    np.add.at(N, (ia, ib), w)
    return W, N + N.T


def fit_counts(W: np.ndarray, N: np.ndarray, iters: int = 200, tol: float = 1e-8) -> np.ndarray:
    p = np.ones(len(W))
    for _ in range(iters):
        denom = (N / (p[:, None] + p[None, :])).sum(axis=1)
        new = np.divide(W, denom, out=np.ones_like(W), where=denom > 0)
        new /= np.exp(np.log(np.maximum(new, 1e-300)).mean())   # fix the scale (geometric mean 1)
        if np.max(np.abs(new - p)) < tol:
            p = new
            break
        p = new
    return _to_elo(np.maximum(p, 1e-300))


def fit_vectorized(ia, ib, sa, n_models: int, **kw) -> np.ndarray:
    return fit_counts(*counts(ia, ib, sa, n_models), **kw)


def bootstrap(ia, ib, sa, n_models: int, rounds: int = 100, seed: int = 0) -> np.ndarray:
    """(rounds, n_models) ratings, each fit on battles resampled with replacement.
    Resampling = multinomial weights, so we never copy the battle arrays."""
    rng = np.random.default_rng(seed)
    out = np.empty((rounds, n_models))
    for r in range(rounds):
        weights = rng.multinomial(len(ia), np.full(len(ia), 1 / len(ia))).astype(float)
        out[r] = fit_counts(*counts(ia, ib, sa, n_models, weights))
    return out


def leaderboard(battles: pd.DataFrame, rounds: int = 100, min_battles: int = 300) -> pd.DataFrame:
    """Rating, 95% CI and rank per model (models with < min_battles are dropped first)."""
    n_per = pd.concat([battles["model_a"], battles["model_b"]]).value_counts()
    keep = n_per[n_per >= min_battles].index
    b = battles[battles["model_a"].isin(keep) & battles["model_b"].isin(keep)]
    models, ia, ib, sa = encode(b)
    rating = fit_vectorized(ia, ib, sa, len(models))
    boot = bootstrap(ia, ib, sa, len(models), rounds)
    lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
    df = pd.DataFrame({"model": models, "rating": rating, "ci_low": lo, "ci_high": hi,
                       "n_battles": n_per.reindex(models).to_numpy()})
    return df.sort_values("rating", ascending=False).assign(rank=lambda d: np.arange(1, len(d) + 1))
