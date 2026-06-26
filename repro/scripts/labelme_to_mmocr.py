#!/usr/bin/env python3
"""Convert LabelMe annotations to MMOCR OCRDataset format."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DET_ROOT = ROOT / "交大视觉印象数据集2026" / "object_detection"
DATA_DIR = DET_ROOT / "data"
ARTIFACT_DIR = ROOT / "repro" / "artifacts" / "textdet"

SEED = 20260623


def prefix_of(name: str) -> str:
    normalized = name.replace("\\", "/").split("/")[-1]
    return normalized.split("-", 1)[0].lower()


def flatten_points(points: list[list[float]]) -> list[float]:
    flat = []
    for x, y in points:
        flat.extend([round(float(x), 2), round(float(y), 2)])
    return flat


def rectangle_to_quad(points: list[list[float]]) -> list[list[float]]:
    (x1, y1), (x2, y2) = points[:2]
    left, right = sorted([float(x1), float(x2)])
    top, bottom = sorted([float(y1), float(y2)])
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def shape_to_instance(shape: dict) -> dict:
    shape_type = shape.get("shape_type", "polygon")
    points = shape.get("points", [])
    if shape_type == "rectangle":
        polygon = rectangle_to_quad(points)
    else:
        polygon = [[float(x), float(y)] for x, y in points]

    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    bbox = [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)]

    return {
        "bbox": bbox,
        "bbox_label": 0,
        "ignore": False,
        "polygon": flatten_points(polygon),
        "text": shape.get("label", "text"),
    }


def load_record(json_path: Path) -> dict:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    image_name = data["imagePath"].replace("\\", "/").split("/")[-1]
    instances = [shape_to_instance(shape) for shape in data.get("shapes", [])]
    return {
        "img_path": f"data/{image_name}",
        "height": int(data["imageHeight"]),
        "width": int(data["imageWidth"]),
        "instances": instances,
        "_prefix": prefix_of(image_name),
    }


def collect_records() -> list[dict]:
    records = []
    for json_path in sorted(DATA_DIR.glob("*.json")):
        records.append(load_record(json_path))
    return records


def split_records(records: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    rng = random.Random(SEED)
    grouped = defaultdict(list)
    for rec in records:
        grouped[rec["_prefix"]].append(rec)

    train, val, test = [], [], []
    for prefix, items in sorted(grouped.items()):
        rng.shuffle(items)
        n = len(items)

        n_train = max(1, int(n * 0.8))
        n_val = int(n * 0.1)
        n_test = n - n_train - n_val

        if n >= 10 and n_val == 0:
            n_val = 1
            n_train -= 1
        if n >= 12 and n_test == 0:
            n_test = 1
            n_train -= 1
        if n_train < 1:
            n_train = 1

        train.extend(items[:n_train])
        val.extend(items[n_train:n_train + n_val])
        test.extend(items[n_train + n_val:n_train + n_val + n_test])

    return train, val, test


def mmocr_payload(records: list[dict]) -> dict:
    data_list = []
    for rec in records:
        rec = dict(rec)
        rec.pop("_prefix", None)
        data_list.append(rec)

    return {
        "metainfo": {
            "dataset_type": "jiaoda_textdet",
            "task_name": "textdet",
            "category": [{"id": 0, "name": "text"}],
        },
        "data_list": data_list,
    }


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def summarize(records: list[dict]) -> dict:
    by_prefix = defaultdict(int)
    for rec in records:
        by_prefix[rec["_prefix"]] += 1
    return dict(sorted(by_prefix.items()))


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    records = collect_records()
    train, val, test = split_records(records)

    write_json(DET_ROOT / "textdet_train.json", mmocr_payload(train))
    write_json(DET_ROOT / "textdet_val.json", mmocr_payload(val))
    write_json(DET_ROOT / "textdet_test.json", mmocr_payload(test))

    summary = {
        "seed": SEED,
        "num_total": len(records),
        "num_train": len(train),
        "num_val": len(val),
        "num_test": len(test),
        "train_prefix_counts": summarize(train),
        "val_prefix_counts": summarize(val),
        "test_prefix_counts": summarize(test),
    }
    write_json(ARTIFACT_DIR / "textdet_split_summary.json", summary)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
