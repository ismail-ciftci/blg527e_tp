"""Rank prior boxes by their misfit to the paper's MMSE curves.

The misfit is the root mean square of log(simulated / paper) over both MMSE curves and all
noise levels of at least LOWEST_SIGMA. 0.10 means a typical disagreement of about 10 percent.

Usage: summarize_scan.py SCAN.csv
"""

import collections
import csv
import itertools
import math
import sys

LOWEST_SIGMA = 0.5  # below this noise level the misfit is no longer driven by the bounds
BOX_FIELDS = ("lambda_low", "lambda_high", "sigma_low", "sigma_high")


def main(scan_path: str) -> None:
    logs = collections.defaultdict(dict)
    means = collections.defaultdict(dict)
    with open(scan_path, encoding="ascii") as handle:
        for row in csv.DictReader(handle):
            box = tuple(float(row[f]) for f in BOX_FIELDS)
            sigma, mean = float(row["sigma"]), float(row["mean_distance"])
            logs[row["variant"]][box, sigma] = math.log(mean / float(row["paper"]))
            means[row["variant"], sigma][box] = (mean, float(row["standard_error"]), float(row["paper"]))
    sigmas = sorted({s for _, s in means}, reverse=True)
    boxes = sorted(next(iter(means.values())))

    def misfit(variants, box, lowest_sigma=LOWEST_SIGMA):
        errors = [logs[v][box, s] for v in variants for s in sigmas if s >= lowest_sigma]
        return math.sqrt(sum(e * e for e in errors) / len(errors))

    ml = [v for v in logs if v.startswith("ML")]
    pcv = [v for v in logs if v.startswith("PCV")]
    print("Best boxes for each pair of formula variants (misfit, lambda range, sigma range)")
    pairs = {}
    for pair in itertools.product(ml, pcv):
        ranked = sorted((misfit(pair, b), b) for b in boxes)
        pairs[pair] = ranked
        print(" + ".join(pair))
        for m, b in ranked[:6]:
            print(f"  {m:.3f}  [{b[0]:g}, {b[1]:g}]  [{b[2]:g}, {b[3]:g}]")
    for variant in ml + pcv:
        best = min((misfit([variant], b), b) for b in boxes)
        print(f"alone: {variant:18s} {best[0]:.3f}  {best[1]}")
    best_pair = min(pairs, key=lambda p: pairs[p][0][0])
    print(f"\nBest lambda_high for each lambda_low, {' + '.join(best_pair)}, sigma_high = 5")
    for low in sorted({b[0] for b in boxes}):
        for lowest in (LOWEST_SIGMA, min(sigmas)):
            row = sorted((misfit(best_pair, b, lowest), b[1]) for b in boxes if b[0] == low and b[3] == 5)
            print(f"  lambda_low={low:<5g} noise levels >= {lowest:g}: "
                  + ", ".join(f"{high:g} ({m:.3f})" for m, high in row[:4]))
    low_l, _, low_s, _ = pairs[best_pair][0][1]
    print(f"\nMisfit of {' + '.join(best_pair)} with lower bounds {low_l:g}, {low_s:g}")
    lam_highs = sorted({b[1] for b in boxes})
    sig_highs = sorted({b[3] for b in boxes})
    print("lambda_high \\ sigma_high " + "".join(f"{s:>7g}" for s in sig_highs))
    for lam in lam_highs:
        print(f"{lam:>24g} " + "".join(f"{misfit(best_pair, (low_l, lam, low_s, s)):7.3f}" for s in sig_highs))
    box = pairs[best_pair][0][1]
    print("\nBest box in detail: simulated mean, standard error, paper")
    for variant, sigma in itertools.product(best_pair, sigmas):
        print(f"  {variant:18s} sigma={sigma:<4g} " + "  ".join(f"{v:.4f}" for v in means[variant, sigma][box]))


if __name__ == "__main__":
    main(*sys.argv[1:])
