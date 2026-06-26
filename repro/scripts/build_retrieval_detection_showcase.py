#!/usr/bin/env python3
"""Build 24 retrieval-detection showcase images."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "交大视觉印象数据集2026"
RET_ROOT = DATA_ROOT / "image_retrieval"
DET_ROOT = DATA_ROOT / "object_detection" / "data"
ART_ROOT = ROOT / "repro" / "artifacts"
SHOWCASE_DIR = ART_ROOT / "showcase"
RESULT_JSON = ART_ROOT / "retrieval" / "opencv_bow_top60_results.json"

CELL_W = 360
CELL_H = 270
MARGIN = 20
TEXT_H = 56


def label_from_path(path_str: str) -> str | None:
    name = Path(path_str).name
    if "-" not in name:
        return None
    return name.split("-", 1)[0].lower()


def detect_candidates(img: np.ndarray) -> list[tuple[float, tuple[int, int, int, int]]]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    h, w = gray.shape
    cands = []

    mser = cv2.MSER_create(5, 60, 200000)
    regions, _ = mser.detectRegions(gray)
    for pts in regions:
        x, y, bw, bh = cv2.boundingRect(pts)
        area = bw * bh
        ar = bw / max(bh, 1)
        fill = len(pts) / max(area, 1)
        if 500 < area < 0.5 * h * w and 0.08 < ar < 12 and 0.08 < fill < 0.9:
            cands.append((area, (x, y, x + bw, y + bh)))

    for invert in [False, True]:
        g = 255 - gray if invert else gray
        for kw, kh in [(25, 5), (15, 5), (35, 7), (9, 9)]:
            rect_k = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
            sq_k = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
            blackhat = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, rect_k)
            grad_x = cv2.Sobel(blackhat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
            grad_x = np.absolute(grad_x)
            mn, mx = grad_x.min(), grad_x.max()
            grad_x = (255 * ((grad_x - mn) / (mx - mn + 1e-6))).astype("uint8")
            grad_x = cv2.morphologyEx(grad_x, cv2.MORPH_CLOSE, rect_k)
            thresh = cv2.threshold(grad_x, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
            thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, sq_k, iterations=2)
            cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                x, y, bw, bh = cv2.boundingRect(c)
                area = bw * bh
                ar = bw / max(bh, 1)
                if 300 < area < 0.7 * h * w and 0.15 < ar < 20:
                    cands.append((area * 1.2, (x, y, x + bw, y + bh)))

    return cands


def merge_boxes(cands: list[tuple[float, tuple[int, int, int, int]]], max_keep: int = 8):
    merged = []
    for score, box in sorted(cands, key=lambda x: x[0], reverse=True):
        x1, y1, x2, y2 = box
        keep = True
        for a1, b1, a2, b2 in merged:
            ix1, iy1 = max(x1, a1), max(y1, b1)
            ix2, iy2 = min(x2, a2), min(y2, b2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            area1 = (x2 - x1) * (y2 - y1)
            area2 = (a2 - a1) * (b2 - b1)
            union = area1 + area2 - inter
            if union and inter / union > 0.25:
                keep = False
                break
        if keep:
            merged.append((x1, y1, x2, y2))
        if len(merged) >= max_keep:
            break
    return merged


def load_gt(stem: str):
    ann_path = DET_ROOT / f"{stem}.json"
    if not ann_path.exists():
        return []
    shapes = json.loads(ann_path.read_text(encoding="utf-8")).get("shapes", [])
    boxes = []
    for s in shapes:
        pts = s["points"]
        if s.get("shape_type") == "rectangle":
            (x1, y1), (x2, y2) = pts[:2]
            boxes.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
        else:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            boxes.append((min(xs), min(ys), max(xs), max(ys)))
    return boxes


def iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union else 0.0


def detect_and_eval(image_path: Path):
    img = cv2.imread(str(image_path))
    if img is None:
        return [], [], "bad", 0.0
    preds = merge_boxes(detect_candidates(img))
    gts = load_gt(image_path.stem)
    if not gts:
        return preds, gts, "na", 0.0
    best_iou = 0.0
    for p in preds:
        for g in gts:
            best_iou = max(best_iou, iou(p, g))
    if best_iou >= 0.3:
        tag = "V"
    elif preds:
        tag = "误检"
    else:
        tag = "漏检"
    return preds, gts, tag, best_iou


def draw_cell(image_path: Path, title: str):
    img = Image.open(image_path).convert("RGB")
    preds, gts, tag, _ = detect_and_eval(image_path)
    draw = ImageDraw.Draw(img)
    for box in gts:
        draw.rectangle(box, outline="#16a34a", width=5)
    for box in preds:
        draw.rectangle(box, outline="#dc2626", width=4)

    canvas = Image.new("RGB", (CELL_W, CELL_H + TEXT_H), "white")
    thumb = img.copy()
    thumb.thumbnail((CELL_W, CELL_H))
    x = (CELL_W - thumb.width) // 2
    y = (CELL_H - thumb.height) // 2
    canvas.paste(thumb, (x, y))

    draw = ImageDraw.Draw(canvas)
    draw.text((10, CELL_H + 8), title[:42], fill="black")
    draw.text((10, CELL_H + 30), f"检测: {tag}", fill="#b91c1c" if tag != "V" else "#166534")
    return canvas, tag


def select_queries(results: list[dict]) -> dict[str, list[str]]:
    query_scores = defaultdict(list)
    for rec in results:
        query_file = rec["query_file"]
        _, _, tag, best_iou = detect_and_eval(DET_ROOT / Path(query_file).name)
        score = best_iou if tag != "bad" else -1.0
        query_scores[label_from_path(query_file)].append((score, query_file))

    selected = {}
    for cls, vals in sorted(query_scores.items()):
        vals.sort(reverse=True)
        selected[cls] = [v[1] for v in vals[:2]]
    return selected


def build_group(record: dict, output_path: Path) -> dict:
    query_file = record["query_file"]
    query_title = f"Query: {Path(query_file).name}"
    query_img = DET_ROOT / Path(query_file).name
    query_cell, query_tag = draw_cell(query_img, query_title)

    annotated_results = []
    for rel in record["retrieved_files"]:
        candidate = DET_ROOT / Path(rel).name
        if candidate.exists():
            annotated_results.append(rel)
        if len(annotated_results) >= 10:
            break
    if len(annotated_results) < 10:
        for rel in record["retrieved_files"]:
            if rel not in annotated_results:
                annotated_results.append(rel)
            if len(annotated_results) >= 10:
                break

    cells = [query_cell]
    tags = [query_tag]
    for idx, rel in enumerate(annotated_results, start=1):
        image_name = Path(rel).name
        image_path = DET_ROOT / image_name if (DET_ROOT / image_name).exists() else RET_ROOT / rel
        cell, tag = draw_cell(image_path, f"Top{idx}: {image_name}")
        cells.append(cell)
        tags.append(tag)

    rows, cols = 3, 4
    canvas = Image.new(
        "RGB",
        (cols * CELL_W + (cols + 1) * MARGIN, rows * (CELL_H + TEXT_H) + (rows + 1) * MARGIN),
        "#f5efe6",
    )
    for idx, cell in enumerate(cells[: rows * cols]):
        r, c = divmod(idx, cols)
        x = MARGIN + c * (CELL_W + MARGIN)
        y = MARGIN + r * (CELL_H + TEXT_H + MARGIN)
        canvas.paste(cell, (x, y))
    canvas.save(output_path)
    return {
        "query_file": query_file,
        "retrieved_files": annotated_results,
        "tags": tags,
        "output": str(output_path),
    }


def main() -> None:
    SHOWCASE_DIR.mkdir(parents=True, exist_ok=True)
    results = json.loads(RESULT_JSON.read_text(encoding="utf-8"))
    selected = select_queries(results)
    result_map = {rec["query_file"]: rec for rec in results}

    groups = []
    for cls, query_files in selected.items():
        for idx, query_file in enumerate(query_files, start=1):
            output_path = SHOWCASE_DIR / f"{cls}_{idx}.png"
            group = build_group(result_map[query_file], output_path)
            groups.append(group)

    (SHOWCASE_DIR / "showcase_summary.json").write_text(
        json.dumps({"selected_queries": selected, "groups": groups}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"saved {len(groups)} showcase groups to: {SHOWCASE_DIR}")


if __name__ == "__main__":
    main()
