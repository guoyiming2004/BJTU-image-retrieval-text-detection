#!/usr/bin/env python3
"""Build 24 retrieval-detection showcase images with MMOCR DBNet."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
from PIL import Image, ImageDraw

from mmocr.apis.inferencers import TextDetInferencer


# ==============================
# Paths and Constants
# ==============================

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "交大视觉印象数据集2026"
RET_ROOT = DATA_ROOT / "image_retrieval"
DET_ROOT = DATA_ROOT / "object_detection" / "data"
ART_ROOT = ROOT / "repro" / "artifacts"

CELL_W = 360
CELL_H = 270
MARGIN = 20
TEXT_H = 56


# ==============================
# Utility Functions
# ==============================


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results",
        default=str(ART_ROOT / "retrieval" / "opencv_bow_top60_results.json"),
        help="Retrieval result JSON path.",
    )
    parser.add_argument(
        "--det-config",
        default=str(ROOT / "repro" / "configs" / "mmocr" / "dbnet_resnet18_jiaoda.py"),
        help="DBNet config path.",
    )
    parser.add_argument(
        "--det-weights",
        required=True,
        help="DBNet checkpoint path.",
    )
    parser.add_argument(
        "--outdir",
        default=str(ART_ROOT / "showcase_dbnet"),
        help="Output directory for showcase images.",
    )
    parser.add_argument(
        "--pred-cache",
        default=None,
        help="Optional JSON cache for detection predictions.",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--score-thr", type=float, default=0.3)
    parser.add_argument(
        "--query-selection",
        choices=("first", "best_iou"),
        default="first",
        help="How to choose 2 query groups per landmark.",
    )
    return parser.parse_args()


def label_from_path(path_str: str) -> str | None:
    name = Path(path_str).name
    if "-" not in name:
        return None
    return name.split("-", 1)[0].lower()


def polygon_to_bbox(poly: list[float]) -> tuple[float, float, float, float]:
    xs = poly[0::2]
    ys = poly[1::2]
    return min(xs), min(ys), max(xs), max(ys)


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def load_gt(stem: str) -> list[tuple[float, float, float, float]]:
    ann_path = DET_ROOT / f"{stem}.json"
    if not ann_path.exists():
        return []
    shapes = json.loads(ann_path.read_text(encoding="utf-8")).get("shapes", [])
    boxes = []
    for shape in shapes:
        pts = shape["points"]
        if shape.get("shape_type") == "rectangle":
            (x1, y1), (x2, y2) = pts[:2]
            boxes.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
        else:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            boxes.append((min(xs), min(ys), max(xs), max(ys)))
    return boxes


def build_inferencer(config_path: Path, weights_path: Path, device: str) -> TextDetInferencer:
    return TextDetInferencer(
        model=str(config_path),
        weights=str(weights_path),
        device=device,
    )


# ==============================
# Detection and Evaluation
# ==============================


def run_detection_cache(
    inferencer: TextDetInferencer,
    image_paths: list[Path],
    batch_size: int,
    score_thr: float,
) -> dict[str, dict]:
    inputs = [str(path) for path in image_paths]
    outputs = inferencer(
        inputs,
        batch_size=batch_size,
        return_vis=False,
        save_vis=False,
        save_pred=False,
        print_result=False,
        pred_score_thr=score_thr,
    )["predictions"]

    cache = {}
    for path, pred in zip(image_paths, outputs):
        cache[str(path)] = pred
    return cache


def evaluate_prediction(pred: dict, image_path: Path, score_thr: float) -> tuple[list, list, str, float]:
    polygons = pred.get("polygons", [])
    scores = pred.get("scores", [])
    pred_boxes = []
    for poly, score in zip(polygons, scores):
        if score >= score_thr:
            pred_boxes.append(polygon_to_bbox(poly))

    gt_boxes = load_gt(image_path.stem)
    if not gt_boxes:
        return pred_boxes, gt_boxes, "na", 0.0

    best_iou = 0.0
    for pred_box in pred_boxes:
        for gt_box in gt_boxes:
            best_iou = max(best_iou, iou(pred_box, gt_box))

    if best_iou >= 0.3:
        tag = "V"
    elif pred_boxes:
        tag = "误检"
    else:
        tag = "漏检"
    return pred_boxes, gt_boxes, tag, best_iou


def select_queries_first(results: list[dict]) -> dict[str, list[str]]:
    selected = defaultdict(list)
    for rec in results:
        cls = label_from_path(rec["query_file"])
        if cls is None or len(selected[cls]) >= 2:
            continue
        selected[cls].append(rec["query_file"])
    return dict(sorted(selected.items()))


def select_queries_best_iou(
    results: list[dict],
    pred_cache: dict[str, dict],
    score_thr: float,
) -> dict[str, list[str]]:
    query_scores = defaultdict(list)
    for rec in results:
        query_file = rec["query_file"]
        image_path = DET_ROOT / Path(query_file).name
        _, _, _, best_iou = evaluate_prediction(pred_cache[str(image_path)], image_path, score_thr)
        query_scores[label_from_path(query_file)].append((best_iou, query_file))

    selected = {}
    for cls, values in sorted(query_scores.items()):
        values.sort(reverse=True)
        selected[cls] = [value[1] for value in values[:2]]
    return selected


# ==============================
# Visualization
# ==============================


def draw_cell(image_path: Path, title: str, pred: dict, score_thr: float):
    image = Image.open(image_path).convert("RGB")
    pred_boxes, gt_boxes, tag, _ = evaluate_prediction(pred, image_path, score_thr)

    draw = ImageDraw.Draw(image)
    for box in gt_boxes:
        draw.rectangle(box, outline="#16a34a", width=5)
    for box in pred_boxes:
        draw.rectangle(box, outline="#dc2626", width=4)

    canvas = Image.new("RGB", (CELL_W, CELL_H + TEXT_H), "white")
    thumb = image.copy()
    thumb.thumbnail((CELL_W, CELL_H))
    x = (CELL_W - thumb.width) // 2
    y = (CELL_H - thumb.height) // 2
    canvas.paste(thumb, (x, y))

    draw = ImageDraw.Draw(canvas)
    draw.text((10, CELL_H + 8), title[:42], fill="black")
    draw.text((10, CELL_H + 30), f"检测: {tag}", fill="#166534" if tag == "V" else "#b91c1c")
    return canvas, tag


def build_group(
    record: dict,
    output_path: Path,
    pred_cache: dict[str, dict],
    score_thr: float,
) -> dict:
    query_file = record["query_file"]
    query_img = DET_ROOT / Path(query_file).name
    query_title = f"Query: {Path(query_file).name}"
    query_cell, query_tag = draw_cell(query_img, query_title, pred_cache[str(query_img)], score_thr)

    chosen = []
    for rel in record["retrieved_files"]:
        candidate = DET_ROOT / Path(rel).name
        if candidate.exists():
            chosen.append(rel)
        if len(chosen) >= 10:
            break
    if len(chosen) < 10:
        for rel in record["retrieved_files"]:
            if rel not in chosen:
                chosen.append(rel)
            if len(chosen) >= 10:
                break

    cells = [query_cell]
    tags = [query_tag]
    for idx, rel in enumerate(chosen, start=1):
        image_name = Path(rel).name
        local_det = DET_ROOT / image_name
        image_path = local_det if local_det.exists() else RET_ROOT / rel
        pred = pred_cache.get(str(image_path), {"polygons": [], "scores": []})
        cell, tag = draw_cell(image_path, f"Top{idx}: {image_name}", pred, score_thr)
        cells.append(cell)
        tags.append(tag)

    rows, cols = 3, 4
    canvas = Image.new(
        "RGB",
        (cols * CELL_W + (cols + 1) * MARGIN, rows * (CELL_H + TEXT_H) + (rows + 1) * MARGIN),
        "#f5efe6",
    )
    for idx, cell in enumerate(cells[: rows * cols]):
        row, col = divmod(idx, cols)
        x = MARGIN + col * (CELL_W + MARGIN)
        y = MARGIN + row * (CELL_H + TEXT_H + MARGIN)
        canvas.paste(cell, (x, y))
    canvas.save(output_path)

    return {
        "query_file": query_file,
        "retrieved_files": chosen,
        "tags": tags,
        "output": str(output_path),
    }


# ==============================
# Main Pipeline
# ==============================


def main() -> None:
    args = parse_args()
    results_path = Path(args.results).resolve()
    output_dir = Path(args.outdir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    pred_cache_path = Path(args.pred_cache).resolve() if args.pred_cache else output_dir / "dbnet_predictions.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))

    result_map = {rec["query_file"]: rec for rec in results}
    if args.query_selection == "first":
        selected = select_queries_first(results)
    else:
        selected = None

    image_paths = []
    if selected is not None:
        for query_files in selected.values():
            for query_file in query_files:
                rec = result_map[query_file]
                query_img = DET_ROOT / Path(query_file).name
                if query_img.exists():
                    image_paths.append(query_img)
                for rel in rec["retrieved_files"][:10]:
                    image_name = Path(rel).name
                    local_det = DET_ROOT / image_name
                    image_paths.append(local_det if local_det.exists() else RET_ROOT / rel)
    else:
        for rec in results:
            query_img = DET_ROOT / Path(rec["query_file"]).name
            if query_img.exists():
                image_paths.append(query_img)
            for rel in rec["retrieved_files"][:10]:
                image_name = Path(rel).name
                local_det = DET_ROOT / image_name
                image_paths.append(local_det if local_det.exists() else RET_ROOT / rel)

    inferencer = build_inferencer(
        config_path=Path(args.det_config).resolve(),
        weights_path=Path(args.det_weights).resolve(),
        device=args.device,
    )
    pred_cache = run_detection_cache(
        inferencer=inferencer,
        image_paths=sorted(set(image_paths)),
        batch_size=args.batch_size,
        score_thr=args.score_thr,
    )
    pred_cache_path.write_text(json.dumps(pred_cache, ensure_ascii=False, indent=2), encoding="utf-8")

    if selected is None:
        selected = select_queries_best_iou(results, pred_cache, args.score_thr)

    groups = []
    for cls, query_files in selected.items():
        for idx, query_file in enumerate(query_files, start=1):
            output_path = output_dir / f"{cls}_{idx}.png"
            groups.append(
                build_group(
                    record=result_map[query_file],
                    output_path=output_path,
                    pred_cache=pred_cache,
                    score_thr=args.score_thr,
                )
            )

    summary = {
        "results_path": str(results_path),
        "det_config": str(Path(args.det_config).resolve()),
        "det_weights": str(Path(args.det_weights).resolve()),
        "score_thr": args.score_thr,
        "selected_queries": selected,
        "groups": groups,
    }
    (output_dir / "showcase_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"saved {len(groups)} DBNet showcase groups to: {output_dir}")


if __name__ == "__main__":
    main()
