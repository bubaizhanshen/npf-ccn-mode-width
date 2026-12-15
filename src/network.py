"""Grid-specific peak limits and month-matched contrasts across stations."""

import json
from scipy.special import ndtr
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def bands(d):
    u = np.log10(d)
    b = np.r_[1.5 * u[0] - 0.5 * u[1], (u[1:] + u[:-1]) / 2, 1.5 * u[-1] - 0.5 * u[-2]]

    def wg(lo, hi):
        w = np.diff(b.clip(np.log10(lo), np.log10(hi)))
        assert np.isclose(w.sum(), np.log10(hi / lo), atol=1e-10, rtol=0), (
            lo,
            hi,
            b[[0, -1]],
        )
        return w

    return np.stack(
        [
            wg(l, h)
            for l, h in [
                (25, 50),
                (12.5, 100),
            ]
        ],
        axis=1,
    )


def probs(y):
    l = y[:, :-1]
    r = y[:, 1:]
    return np.where(l > 0, ndtr(-l) - ndtr(-r), ndtr(r) - ndtr(l))


def cap(d, center, total, s):
    ix = total > 0
    x = np.log(d)
    b = np.r_[1.5 * x[0] - 0.5 * x[1], (x[1:] + x[:-1]) / 2, 1.5 * x[-1] - 0.5 * x[-2]]
    e = np.r_[b[:-1][ix], b[1:][ix][-1]]
    a = center[ix]
    q = total[ix]
    x = x[ix]
    i, j = np.flatnonzero(a > 0)[[0, -1]]
    assert i >= 2 and j <= len(q) - 3
    # Tail bound compares all numerator support to complete flank channels.
    k = i // 2
    h = (j + len(q) + 1) // 2
    lo = e[0] - 3
    hi = e[-1] + 3
    L = (
        a.sum()
        / q[:k].sum()
        * np.exp(-((e[i] - lo) ** 2 - (e[k] - lo) ** 2) / (2 * s * s))
    )
    U = (
        a.sum()
        / q[h:].sum()
        * np.exp(-((hi - e[j + 1]) ** 2 - (hi - e[h]) ** 2) / (2 * s * s))
    )
    mu = np.linspace(lo, hi, int(np.ceil((hi - lo) / 0.003)) + 1)
    step = mu[1] - mu[0]
    density = np.exp(-0.5 * ((x[None, :] - mu[:, None]) / s) ** 2)
    avg = probs((e[None, :] - mu[:, None]) / s) / np.diff(e)
    v = []
    for basis in [density, avg]:
        ratio = (basis @ a) / (basis @ q)
        # max |(log ratio)''| <= support length squared / (4*s^4)
        lower = ratio.max()
        bound = lower * np.exp(step**2 * (e[-1] - e[0]) ** 2 / (32 * s**4)) + 1e-10
        assert max(L, U) < lower and 0 < ratio.argmax() < len(mu) - 1
        v.append([lower, bound, np.exp(mu[ratio.argmax()])])
    return [*v[0], *v[1], max(L, U), max(t[1] for t in v)]


def run(folder, output):
    grids = json.loads((folder / "grids.json").read_text())
    limits = {}
    for grid, diam in grids.items():
        d = np.array(diam)
        w = bands(d)
        limits[grid] = cap(d, w[:, 0], w[:, 1], np.log(1.59))[-1]
    pd.Series(limits, name="cap").to_csv(output / "limits.csv", index_label="grid")
    tags = pd.read_csv(folder / "tags.csv", parse_dates=[0])
    tags.columns = ["date", "site", "tag", "confidence"]
    labels = tags[tags.tag.isin([0, 1])].groupby(["site", "date"]).tag
    labels = labels.mean().where(labels.nunique() == 1).dropna().unstack("site")
    segments = pd.read_csv(folder / "segments.csv")
    with np.load(folder / "native.npz", allow_pickle=False) as data:
        central, total = data["x"][:, :2].T
        fid = data["fid"]
        time = pd.to_datetime(data["stamp"], unit="h")
    if (
        fid.min() < 0
        or fid.max() >= len(segments)
        or not (len(fid) == len(time) == len(central))
    ):
        raise ValueError("Invalid segment indices or time dimension")
    bound = segments.grid.map(limits).to_numpy()[fid]
    if not np.isfinite(bound).all():
        raise ValueError("Missing instrument grid")
    # Lower central counts by 10% and raise both flanks by 10%.
    high = 0.90 * central > 1.10 * np.maximum(total - central, 0) * bound / (1 - bound)
    daytime = (time.hour >= 8) & (time.hour < 18)
    rows = []
    for site, group in segments.groupby("site"):
        if site in ("DE0044R", "DE0055B") or site not in labels:
            continue
        keep = np.isin(fid, group.index) & daytime
        index = time[keep]
        if not index.is_unique or not index.is_monotonic_increasing:
            raise ValueError("Supply unique chronological station hours")
        days = index.floor("D")
        dates, n = np.unique(days, return_counts=True)
        dates = pd.DatetimeIndex(dates[n == 10])
        hours = high[keep][days.isin(dates)].reshape(-1, 10)
        sustained = (hours[:, 1:] & hours[:, :-1]).any(1)
        day = pd.DataFrame(
            dict(hit=sustained, tag=labels[site].reindex(dates)), index=dates
        ).dropna()
        month = (
            day.groupby([day.index.strftime("%Y%m"), day.tag])
            .hit.agg(["size", "mean"])
            .unstack()
            .dropna()
        )
        if len(month) < 6 or len(month["size"].columns) != 2:
            continue
        counts = month["size"].sum()
        if counts.min() < 20:
            continue
        weights = 2 * month["size"].prod(axis=1) / month["size"].sum(axis=1)
        ref, event = np.average(month["mean"][[0, 1]], axis=0, weights=weights)
        rows.append(
            dict(
                site=site,
                m=len(month),
                n1=counts[1],
                n0=counts[0],
                event=event,
                ref=ref,
                hit=event - ref,
            )
        )
    if not rows:
        raise ValueError("No eligible stations")
    z = pd.DataFrame(rows)
    z.to_csv(output / "stations.csv", index=False)
    print(len(z), "stations")
    print(z[["m", "n1", "n0"]].sum())
    print(z[["event", "ref", "hit"]].mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.folder, args.output)
