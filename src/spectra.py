"""Lognormal fits and held-out channel reconstruction for bin-integrated counts."""

import numpy as np
from scipy.optimize import nnls, lsq_linear
from scipy.special import ndtr


def fit(N, b, sig):
    """Fit 47 broad and 13 local components, conserving observed total number."""
    u = b * np.log(10)
    mu = np.geomspace(5, 700, 47)
    ext = 25 * 2 ** ((np.arange(13) + 0.5) / 13)
    s = np.log(np.r_[np.full(len(mu), 1.59), np.full(len(ext), sig)])
    z = (u[:, None] - np.log(np.r_[mu, ext])) / s
    A = np.diff(ndtr(z), axis=0)
    w = np.sqrt(np.diff(b))
    B = A / w[:, None]
    norm = np.linalg.norm(B, axis=0)
    j = norm > 1e-6
    B = B[:, j] / norm[j]

    def calc(y):
        try:
            x = nnls(B, y, maxiter=1000)[0]
        except RuntimeError:
            sol = lsq_linear(B, y, bounds=(0, np.inf), method="bvls", max_iter=1000)
            assert sol.success
            x = sol.x
        return (B @ x) * w

    v = np.stack([calc(y / w) for y in N])
    v *= N.sum(1)[:, None] / v.sum(1)[:, None]
    np.testing.assert_allclose(v.sum(1), N.sum(1), atol=1.0e-7)
    return v


def cut(N, b, amount):
    """Invert cumulative counts to get log10 activation diameter in nm."""
    F = N.sum(1) - amount
    cum = np.cumsum(N, axis=1)
    j = (cum < F[:, None]).sum(1).clip(max=N.shape[1] - 1)
    k = np.arange(len(j))
    z = b[j + 1] - (cum[k, j] - F) * np.diff(b)[j] / np.maximum(N[k, j], 1.0e-18)
    return np.where((amount > 0) & (F > 0), z, np.nan)


def pred(N, b, d):
    """Integrate above a per-observation log10 activation diameter."""
    return (N * np.clip((b[None, 1:] - d[:, None]) / np.diff(b), 0, 1)).sum(1)


def blind(X, b, sig, pieces=12):
    """Withhold every third log-diameter block in turn. Never rescale using held-out bins."""
    u = np.log(10) * b
    mid = (u[:-1] + u[1:]) / 2
    centers = np.r_[np.geomspace(5, 700, 47), 25 * 2 ** ((np.arange(13) + 0.5) / 13)]
    A = np.diff(
        ndtr(
            (u[:, None] - np.log(centers))
            / np.log(np.r_[np.full(47, 1.59), np.full(13, sig)])
        ),
        axis=0,
    )
    R = np.empty_like(X)
    folds = np.floor(pieces * (mid - u[0]) / (u[-1] - u[0])).astype(int) % 3
    for k in range(3):
        sel = folds != k
        w = np.sqrt(np.diff(b)[sel])
        B = A[sel] / w[:, None]
        norm = np.linalg.norm(B, axis=0)
        j = norm > 1e-6
        B = B[:, j] / norm[j]

        def solve(y):
            try:
                return nnls(B, y, maxiter=2000)[0]
            except RuntimeError:
                v = lsq_linear(B, y, bounds=(0, np.inf), method="bvls", max_iter=1400)
                assert v.success
                return v.x

        q = np.stack([solve(y) for y in X[:, sel] / w])
        R[:, ~sel] = q @ (A[~sel][:, j] / norm[j]).T
    return np.abs(X - R).sum(1) / X.sum(1)


def load_observations(prefix):
    """Load a single station and check the common grid and interval alignment."""
    import pandas as pd

    obs = pd.read_csv(str(prefix) + ".csv", parse_dates=["day"])
    with np.load(str(prefix) + ".npz", allow_pickle=False) as z:
        counts = np.asarray(z["N"], dtype=float)
        edges = np.asarray(z["edges"], dtype=float)
    if (
        edges.ndim != 1
        or counts.shape != (len(obs), len(edges) - 1)
        or not np.all(np.diff(edges) > 0)
    ):
        raise ValueError("Expected one row per observation and increasing bin edges")
    if not np.isfinite(counts).all() or counts.min() < 0 or counts.sum(1).min() <= 0:
        raise ValueError("Invalid particle counts")
    if not np.isfinite(obs[["top", "hi", "lo"]].values).all() or obs.day.isna().any():
        raise ValueError("Provide complete coincident CCN measurements and day labels")
    obs["id"] = np.arange(len(obs))
    obs["year"] = obs.day.dt.year
    if obs.loc[obs.tag == 1, "year"].nunique() < 2:
        raise ValueError("At least two years with NPF observations are required")
    return obs, counts, edges
