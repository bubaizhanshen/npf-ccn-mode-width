"""Forward selection of mode width with day weighting and held-out size channels."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from spectra import fit, blind, cut, load_observations


def losses(metrics, names, levels, obs, Z, edges, thresholds, R):
    out = {k: R @ v for k, v in zip(names, metrics)}
    ma = []
    for k, col in enumerate(levels):
        f = np.clip((edges[1:] - thresholds[k]) / np.diff(edges), 0, 1)
        e = R @ abs(Z @ f - obs[:, [k]])
        out[col] = e
        ma.append(e / (R @ obs[:, [k]]))
    out["multi"] = 100 * sum(ma) / len(ma)
    return out


def choose(d, allow):
    def best(x, extra=True):
        eligible = allow & extra
        low = np.min(np.where(eligible, x, np.inf), axis=-1, keepdims=True)
        assert np.isfinite(low).all()
        return np.argmax(eligible & (x <= low + 1.0e-10), axis=-1)

    a = d["size"]
    b = d["multi"]
    mn = lambda x: np.min(np.where(allow, x, np.inf), axis=-1, keepdims=True)
    picks = dict(
        M1=best(d["top"]),
        M2=best(b),
        M3=best(a),
        M4=best(a / np.maximum(mn(a), 1e-15) + b / np.maximum(mn(b), 1e-15)),
        M5=best(b, a <= 1.05 * mn(a)),
        tight=best(b, a <= 1.02 * mn(a)),
        loose=best(b, a <= 1.10 * mn(a)),
        low=best(d["lo"]),
    )
    if "blind" in d:
        picks["blind"] = best(d["blind"])
    return picks


def run(station, output):
    t, X, b = load_observations(station)
    g = t[t.tag == 1].copy()
    x = X[g.id]
    q = np.arange(120, 181)
    Z = np.stack([fit(x, b, w / 100) for w in q], axis=1)
    size = 100 * abs(Z - x[:, None, :]).sum(2) / x.sum(1)[:, None]
    L = [size]
    for pieces in (12, 6, 18):
        L.append(np.stack([100 * blind(x, b, w / 100, pieces) for w in q], axis=1))
    names = ["size", "blind", "wide_gap", "small_gap"]
    H = ["top", "hi", "lo"]
    Y = g[H].values
    dw = 1 / g.groupby("day").day.transform("size").values
    ds = np.array([cut(X, b, t[col].values) for col in H])
    rows = []
    for y in sorted(g.year.unique())[1:]:
        train = g.year.values < y
        test = g.year.values == y
        R = np.stack([dw * train, dw * test])
        days = R.sum(1)
        th = np.nanmedian(ds[:, t.year.values < y], axis=1)
        if not np.isfinite(th).all():
            raise ValueError("No invertible calibration for a supersaturation")
        r = losses(L, names, H, Y, Z, b, th, R / days[:, None])
        opt = choose({k: x[0] for k, x in r.items()}, np.ones(len(q), dtype=bool))
        for code, j in opt.items():
            rows.append(
                dict(
                    year=y,
                    method=code,
                    train=int(round(days[0])),
                    days=int(round(days[1])),
                    gsd=q[j] / 100,
                    **{k: v[1, j] for k, v in r.items()},
                )
            )
    d = pd.DataFrame(rows)
    d.to_csv(output / "annual_selection.csv", index=False)
    z = d.groupby("method").days.sum().to_frame()
    for col in d.columns[4:]:
        z[col] = d.assign(w=d[col] * d.days).groupby("method").w.sum() / z.days
    z.to_csv(output / "summary.csv")
    print(z.round(3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "station", type=Path, help="Station file prefix without .npz or .csv"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.station, args.output)
