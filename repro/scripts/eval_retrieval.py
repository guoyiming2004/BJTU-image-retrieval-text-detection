#!/usr/bin/env python3
"""Evaluate retrieval results with Precision@K.

Expected result JSON format:

[
  {
    "query_file": "query/fhy-xxxx.jpg",
    "retrieved_files": [
      "base/BJTU/fhy-yyyy.jpg",
      "base/util_pic/oxford_0001.jpg"
    ]
  }
]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


TOPK_VALUES = (20, 40, 60)


def label_from_path(path_str: str) -> str | None:
    name = Path(path_str).name
    if "-" not in name:
        return None
    return name.split("-", 1)[0].lower()


def precision_at_k(query_label: str, retrieved_files: list[str], k: int) -> float:
    topk = retrieved_files[:k]
    if not topk:
        return 0.0
    hits = 0
    for item in topk:
        if label_from_path(item) == query_label:
            hits += 1
    return hits / k


def evaluate(records: list[dict]) -> dict:
    overall = {k: [] for k in TOPK_VALUES}
    per_class = {}

    for rec in records:
        query_label = label_from_path(rec["query_file"])
        if query_label is None:
            continue
        retrieved_files = rec.get("retrieved_files", [])
        per_class.setdefault(query_label, {k: [] for k in TOPK_VALUES})

        for k in TOPK_VALUES:
            score = precision_at_k(query_label, retrieved_files, k)
            overall[k].append(score)
            per_class[query_label][k].append(score)

    def avg(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 6) if xs else 0.0

    return {
        "overall": {f"P@{k}": avg(v) for k, v in overall.items()},
        "per_class": {
            cls: {f"P@{k}": avg(v) for k, v in scores.items()}
            for cls, scores in sorted(per_class.items())
        },
        "num_queries": len(records),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", required=True, help="Path to retrieval result JSON")
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output JSON path. Defaults to alongside input file.",
    )
    args = parser.parse_args()

    input_path = Path(args.results).resolve()
    records = json.loads(input_path.read_text(encoding="utf-8"))
    summary = evaluate(records)

    if args.output:
        output_path = Path(args.output).resolve()
    else:
        output_path = input_path.with_name(input_path.stem + "_eval.json")

    output_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"saved: {output_path}")


if __name__ == "__main__":
    main()
