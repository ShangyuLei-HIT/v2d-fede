#!/usr/bin/env python3
"""Plot sealed receipt-derived CSVs with matplotlib; preserve every candidate."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from fede.rsi.round_archive import RoundArchive


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args(argv)
    # Rebuild the CSV from verified immutable seals before plotting it. A
    # hand-edited derived CSV must never become a published capability point.
    RoundArchive(args.archive).report()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (args.archive / "reports/growth_curve.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("no sealed rounds to plot")
    figures = args.archive / "reports/figures"
    figures.mkdir(parents=True, exist_ok=True)
    # Separate protocol/panel groups; never connect different-budget or
    # different-case conditions into a misleading single improvement line.
    groups = {}
    for row in rows:
        groups.setdefault((row["protocol_hash"], row["case_matrix_hash"], row["synthetic"]), []).append(row)
    for group_index, (_, members) in enumerate(groups.items()):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
        x = list(range(len(members)))
        labels = [row["round_id"] for row in members]
        for key, label in (("final_failure_rate", "Final failure / closed"),
                           ("success_per_planned", "Success / planned"),
                           ("closure_coverage", "Closure / planned"),
                           ("unresolved_per_planned", "Unresolved / planned")):
            axes[0].plot(x, [float(row[key]) if row[key] else float("nan") for row in members],
                         marker="o", label=label)
        bottom = [0.] * len(members)
        for key, label in (("S0", "First success"), ("Sr", "Recovery success"),
                           ("F0", "Complete fail"), ("Fr", "Correction still fail")):
            values = [int(row[key]) / int(row["N_planned"]) for row in members]
            axes[1].bar(x, values, bottom=bottom, label=label)
            bottom = [a + b for a, b in zip(bottom, values)]
        axes[1].bar(x, [1-v for v in bottom], bottom=bottom, label="No terminal verdict", color="#aaa")
        for axis in axes:
            axis.set_xticks(x, labels, rotation=20)
            axis.set_ylim(0, 1.05)
            axis.legend(fontsize=8)
        synthetic = all(row["synthetic"].lower() == "true" for row in members)
        fig.suptitle(("SYNTHETIC fixture — no measured capability" if synthetic else
                      "Agent research rounds — descriptive single campaign") + " | all candidates")
        for suffix in ("svg", "pdf"):
            fig.savefig(figures / f"growth_{group_index:02d}.{suffix}")
        plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
