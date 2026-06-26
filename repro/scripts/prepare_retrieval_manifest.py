#!/usr/bin/env python3
"""Generate retrieval manifests for the experiment dataset.

This script does not run any model. It only scans the dataset and creates a
stable manifest that later retrieval scripts can consume.
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "交大视觉印象数据集2026" / "image_retrieval"
BASE_ROOT = DATA_ROOT / "base"
QUERY_ROOT = DATA_ROOT / "query"
OUTPUT_ROOT = ROOT / "repro" / "artifacts" / "retrieval"

VALID_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".JPG", ".JPEG", ".PNG"}


def label_from_name(name: str) -> str:
    return name.split("-", 1)[0].lower()


def scan_base() -> list[dict]:
    entries = []
    for subdir in sorted([BASE_ROOT / "BJTU", BASE_ROOT / "util_pic"]):
        source = subdir.name
        for path in sorted(subdir.rglob("*")):
            if not path.is_file() or path.suffix not in VALID_SUFFIXES:
                continue
            entry = {
                "id": path.stem,
                "file_name": path.name,
                "relative_path": str(path.relative_to(DATA_ROOT)),
                "source_dir": source,
                "eval_label": label_from_name(path.name) if source == "BJTU" else None,
                "is_jiaoda_candidate": source == "BJTU",
            }
            entries.append(entry)
    return entries


def scan_query() -> list[dict]:
    entries = []
    for path in sorted(QUERY_ROOT.rglob("*")):
        if not path.is_file() or path.suffix not in VALID_SUFFIXES:
            continue
        entry = {
            "id": path.stem,
            "file_name": path.name,
            "relative_path": str(path.relative_to(DATA_ROOT)),
            "eval_label": label_from_name(path.name),
        }
        entries.append(entry)
    return entries


def summarize(base_entries: list[dict], query_entries: list[dict]) -> dict:
    label_counts = {}
    for item in query_entries:
        label = item["eval_label"]
        label_counts[label] = label_counts.get(label, 0) + 1

    return {
        "data_root": str(DATA_ROOT),
        "num_base": len(base_entries),
        "num_query": len(query_entries),
        "num_base_bjtu": sum(1 for x in base_entries if x["source_dir"] == "BJTU"),
        "num_base_util_pic": sum(1 for x in base_entries if x["source_dir"] == "util_pic"),
        "query_label_counts": dict(sorted(label_counts.items())),
    }


def dump_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    base_entries = scan_base()
    query_entries = scan_query()
    stats = summarize(base_entries, query_entries)

    dump_json(OUTPUT_ROOT / "base_manifest.json", base_entries)
    dump_json(OUTPUT_ROOT / "query_manifest.json", query_entries)
    dump_json(OUTPUT_ROOT / "retrieval_stats.json", stats)

    print(f"base entries: {len(base_entries)}")
    print(f"query entries: {len(query_entries)}")
    print(f"artifacts saved to: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
