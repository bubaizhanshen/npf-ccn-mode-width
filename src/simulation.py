"""Known-width recovery under measurement noise and activation diameter bias."""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import ndtr


def run(output):
    rng = np.random.default_rng(121526)
    q = np.linspace(1.1, 1.9, 81)
    b = np.linspace(np.log10(10), np.log10(450), 45)
    A0 = 4 * 0.0728 * 0.01801528 / (8.314462618 * 298.48 * 1000) * 1e9
    S = np.array([0.002, 0.005, 0.010])
    threshold = lambda k: A0 * np.cbrt(4 / (27 * k * np.log1p(S) ** 2))

    def density(d, g):
        return np.diff(
            ndtr((b[None, :] - np.log10(d)) / np.log10(np.atleast_1d(g)[:, None])),
            axis=1,
        )

    def activated(d, g, k):
        return ndtr(np.log(d / threshold(k)) / np.log(np.atleast_1d(g)[:, None]))

    rows = []
    surface = []
    n = 500
    for w in (1.25, 1.40, 1.59):
        for d in (25, 35, 45, 60):
            P = 2500 * density(d, q) + 750 * density(155, 1.55)
            i = abs(q - w).argmin()
            target = 2500 * activated(d, w, 0.15) + 750 * activated(155, 1.55, 0.30)
            for noise in (0, 0.05, 0.10):
                # Noise is independent between channels and counter settings. Same realization for each selection strategy.
                y = target * np.exp(rng.normal(-(noise**2) / 2, noise, (n, 3)))
                x = P[i] * np.exp(rng.normal(-(noise**2) / 2, noise, (n, len(b) - 1)))
                loss = abs(x[:, None] - P).sum(2) / x.sum(1)[:, None]
                best = loss.min(1)[:, None]
                for delta in [-0.2, -0.1, 0.0, 0.1, 0.2]:
                    k = 0.15 / (1 + delta) ** 3
                    a = 2500 * activated(d, q, k) + 750 * activated(155, 1.55, 0.30)
                    e = abs(y[:, None] - a) / y[:, None]
                    costs = {
                        "single": e[:, :, 2],
                        "multi": e.mean(2),
                        "spectrum": loss,
                        "guard": np.where(
                            loss <= 1.05 * best + 1e-12, e.mean(2), np.inf
                        ),
                    }
                    for method, cost in costs.items():
                        j = np.argmin(cost, axis=1)
                        g = q[j]
                        if not delta and not noise:
                            assert np.allclose(g, w)
                        rows.append(
                            dict(
                                truth=w,
                                Dg=d,
                                noise=noise,
                                diameter_bias=delta,
                                method=method,
                                draws=n,
                                mae=abs(g - w).mean(),
                                bias=(g - w).mean(),
                                recovery=(abs(g - w) <= 0.05 + 1.0e-10).mean(),
                                boundary=np.isin(j, [0, len(q) - 1]).mean(),
                                relative_count_error=abs(
                                    (a[j] - target) / target
                                ).mean(),
                                true_spectrum_error=(
                                    abs(P[j] - P[i]).sum(1) / P[i].sum()
                                ).mean(),
                            )
                        )
            if d == 35 and w == 1.4:
                for k in np.linspace(0.06, 0.34, 141):
                    a = 2500 * activated(d, q, k) + 750 * activated(155, 1.55, 0.30)
                    for j, g in enumerate(q):
                        e = abs(a[j] - target[0]) / target[0]
                        surface.append(
                            dict(
                                kappa=k,
                                gsd=g,
                                single=e[-1],
                                multi=e.mean(),
                                spectrum=abs(P[j] - P[i]).sum() / P[i].sum(),
                            )
                        )
    pd.DataFrame(rows).to_csv(output / "known_truth.csv", index=False)
    pd.DataFrame(surface).to_csv(output / "identifiability.csv", index=False)
    print(
        pd.DataFrame(rows)
        .query("noise==0.05")
        .groupby(["diameter_bias", "method"])[["mae", "recovery", "boundary"]]
        .mean()
        .round(3)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    run(args.output)
