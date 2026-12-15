"""Recalibrate activation while keeping both spectra fixed. Resample paired months."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from spectra import fit, cut, load_observations


def run(station, output):
    g, X, b = load_observations(station)
    site = station.name
    rows = []
    pairs = []
    y = g.top.to_numpy()
    years = g.day.dt.year.values
    events = g.tag.values == 1
    month, keys = pd.factorize(g.day.dt.to_period("M"))
    dw = 1 / g.groupby("day").day.transform("size").values
    B, F = fit(X[events], b, 1.59), fit(X[events], b, 1.3)
    D = np.log10(10 ** cut(X, b, y))
    J = np.linspace(b[0], b[-1], 1601)
    errors = abs(
        X @ np.clip((b[None, 1:] - J[:, None]) / np.diff(b), 0, 1).T - y[:, None]
    )
    W = np.random.default_rng(184).exponential(size=(1600, len(keys)))
    draws = {}
    diagnostics = []
    for case in ["median", "minimum_MAE", "event_minimum_MAE"]:
        boot = np.zeros((len(W), 4))
        point = np.zeros(4)
        cuts = []
        for yr in np.unique(years[events]):
            tr = years != yr
            test = events & (years == yr)
            K = years[events] == yr
            if case == "event_minimum_MAE":
                tr &= events
            if case == "median":
                ids = np.argsort(D)
                ids = ids[tr[ids] & np.isfinite(D[ids])]
                d = np.median(D[ids])
                ss = np.cumsum(W[:, month[ids]], axis=1)
                db = D[ids[(ss < 0.5 * ss[:, [-1]]).sum(1)]]
            else:
                H = np.zeros((len(keys), len(J)))
                np.add.at(H, month[tr], errors[tr] * dw[tr, None])
                d = J[H.sum(0).argmin()]
                db = J[(W @ H).argmin(1)]
            cuts.append(10**d)
            for start in range(0, len(W) + 1, 200):
                a = np.r_[d, db][start : start + 200]
                A = np.clip((b[None, 1:] - a[:, None]) / np.diff(b), 0, 1).T
                p, u, v = [z @ A for z in [X[test], B[K], F[K]]]
                wt = (
                    np.vstack([np.ones((1, test.sum())), W[:, month[test]]])[
                        start : start + 200
                    ].T
                    * dw[test, None]
                )
                y0 = y[test, None]
                if start == 0:
                    for label, fit_values, ccn in [
                        ("broad", B[K], u[:, 0]),
                        ("flexible", F[K], v[:, 0]),
                    ]:
                        shift = ccn - p[:, 0]
                        initial = p[:, 0] - y[test]
                        error = np.abs(ccn - y[test])
                        nerr = np.abs(fit_values - X[test]).sum(1) / X[test].sum(1)
                        diagnostics.append(
                            pd.DataFrame(
                                dict(
                                    day=g.day[test].values,
                                    calibration=case,
                                    model=label,
                                    size_pct=100 * nerr,
                                    ccn_mae=error,
                                    bias=initial,
                                    shift=shift,
                                    cancellation=np.abs(initial)
                                    + np.abs(shift)
                                    - error,
                                )
                            )
                        )
                results = np.stack(
                    [
                        wt.sum(0),
                        (wt * (abs(u - p) - abs(v - p))).sum(0),
                        (wt * (abs(u - y0) - abs(v - y0))).sum(0),
                        (wt * abs(p - y0)).sum(0),
                    ],
                    axis=1,
                )
                if not start:
                    point += results[0]
                    boot[: len(results) - 1] += results[1:]
                else:
                    boot[start - 1 : start - 1 + len(a)] += results
        z = boot[:, 1:] / boot[:, [0]]
        # Positive gain means lower MAE for the flexible reconstruction.
        # The same month weights apply to both calibrations in every fold.
        base = np.vstack([point[1:] / point[0], z])
        draws[case] = np.c_[base, base[:, 0] - base[:, 1]]
        for i, k in enumerate(["size", "gain", "raw"]):
            rows.append(
                [
                    site,
                    case,
                    k,
                    min(cuts),
                    max(cuts),
                    point[0],
                    point[i + 1] / point[0],
                    *np.quantile(z[:, i], [0.025, 0.975]),
                ]
            )
    delta = draws["event_minimum_MAE"] - draws["minimum_MAE"]
    assert np.allclose(delta[:, 1], delta[:, 0] - delta[:, 3], atol=1e-9)
    for j, term in enumerate(["size", "gain", "raw", "lost_cancellation"]):
        pairs.append(
            [
                site,
                term,
                draws["minimum_MAE"][0, j],
                draws["event_minimum_MAE"][0, j],
                delta[0, j],
                *np.quantile(delta[1:, j], [0.025, 0.975]),
            ]
        )
    daily = pd.concat(diagnostics).groupby(["calibration", "model", "day"]).mean()
    daily.groupby(level=[0, 1]).mean().to_csv(output / "diagnostics.csv")
    p = pd.DataFrame(pairs, columns="site term all_days npf_days change lo hi".split())
    p.to_csv(output / "calibration_change.csv", index=False)
    r = pd.DataFrame(
        rows, columns="site calibration term cut_min cut_max days value lo hi".split()
    )
    r.to_csv(output / "retrain.csv", index=False)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "station", type=Path, help="Station file prefix without .npz or .csv"
    )
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.station, args.output)
