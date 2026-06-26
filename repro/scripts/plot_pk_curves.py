#!/usr/bin/env python3
"""Plot per-class P@K curves from retrieval result JSON."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt


def label_from_path(path_str: str) -> str | None:
    name = Path(path_str).name
    if "-" not in name:
        return None
    return name.split("-", 1)[0].lower()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, help="retrieval result json")
    parser.add_argument("--outdir", required=True, help="output directory for plots")
    return parser.parse_args()


def compute_curves(records: list[dict], max_k: int = 60) -> dict[str, list[float]]:
    per_class_scores = defaultdict(lambda: [[] for _ in range(max_k)])
    for rec in records:
        query_label = label_from_path(rec["query_file"])
        if query_label is None:
            continue
        retrieved = rec["retrieved_files"]
        hits = 0
        for k in range(1, max_k + 1):
            if k <= len(retrieved) and label_from_path(retrieved[k - 1]) == query_label:
                hits += 1
            per_class_scores[query_label][k - 1].append(hits / k)

    curves = {}
    for cls, score_lists in per_class_scores.items():
        curves[cls] = [
            round(sum(values) / len(values), 6) if values else 0.0 for values in score_lists
        ]
    return dict(sorted(curves.items()))


def main() -> None:
    args = parse_args()
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)

    records = json.loads(Path(args.results).read_text(encoding="utf-8"))
    curves = compute_curves(records)
    k_values = list(range(1, 61))

    combined_fig, axes = plt.subplots(3, 4, figsize=(20, 12), sharex=True, sharey=True)
    axes = axes.flatten()

    for idx, (cls, values) in enumerate(curves.items()):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(k_values, values, color="#205781", linewidth=2)
        ax.set_title(f"{cls.upper()} P@K")
        ax.set_xlabel("K")
        ax.set_ylabel("Precision")
        ax.grid(alpha=0.3)
        ax.set_xlim(1, 60)
        ax.set_ylim(0, 1.0)
        fig.tight_layout()
        fig.savefig(outdir / f"{cls}_pk_curve.png", dpi=180)
        plt.close(fig)

        axes[idx].plot(k_values, values, color="#205781", linewidth=2)
        axes[idx].set_title(cls.upper())
        axes[idx].grid(alpha=0.3)
        axes[idx].set_xlim(1, 60)
        axes[idx].set_ylim(0, 1.0)

    combined_fig.tight_layout()
    combined_fig.savefig(outdir / "all_pk_curves.png", dpi=180)
    plt.close(combined_fig)

    (outdir / "pk_curves_summary.json").write_text(
        json.dumps(curves, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"saved curves to: {outdir}")


if __name__ == "__main__":
    main()
