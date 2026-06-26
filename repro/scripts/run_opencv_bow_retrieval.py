#!/usr/bin/env python3
"""Run an OpenCV SIFT + Bag-of-Visual-Words retrieval baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PIL import UnidentifiedImageError
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "交大视觉印象数据集2026" / "image_retrieval"
ARTIFACT_ROOT = ROOT / "repro" / "artifacts" / "retrieval"
SHOW_PROGRESS = False


def load_manifest(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_gray_image(path: Path, image_size: int) -> np.ndarray:
    image = Image.open(path).convert("L")
    image.thumbnail((image_size, image_size))
    return np.array(image)


def create_sift(nfeatures: int) -> cv2.SIFT:
    return cv2.SIFT_create(nfeatures=nfeatures)


def extract_descriptors(
    manifest: list[dict],
    image_root: Path,
    image_size: int,
    nfeatures: int,
) -> tuple[list[np.ndarray | None], list[str]]:
    sift = create_sift(nfeatures=nfeatures)
    descriptors = []
    rel_paths = []
    bad_images = []

    for item in tqdm(manifest, desc="sift", leave=False, disable=not SHOW_PROGRESS):
        try:
            image = load_gray_image(image_root / item["relative_path"], image_size)
            _, desc = sift.detectAndCompute(image, None)
        except (OSError, UnidentifiedImageError, ValueError):
            desc = None
            bad_images.append(item["relative_path"])
        descriptors.append(desc)
        rel_paths.append(item["relative_path"])

    if bad_images:
        print(f"warning: skipped {len(bad_images)} unreadable images")

    return descriptors, rel_paths


def sample_descriptor_bank(
    descriptors: list[np.ndarray | None],
    max_images: int,
    max_desc_per_image: int,
) -> np.ndarray:
    bank = []
    used = 0
    for desc in descriptors:
        if desc is None or len(desc) == 0:
            continue
        if used >= max_images:
            break
        bank.append(desc[:max_desc_per_image])
        used += 1

    if not bank:
        raise RuntimeError("No SIFT descriptors were extracted for vocabulary training.")
    return np.concatenate(bank, axis=0)


def descriptors_to_histograms(
    descriptors: list[np.ndarray | None],
    centers: np.ndarray,
    vocab_size: int,
) -> np.ndarray:
    histograms = np.zeros((len(descriptors), vocab_size), dtype=np.float32)

    for idx, desc in enumerate(tqdm(descriptors, desc="hist", leave=False, disable=not SHOW_PROGRESS)):
        if desc is None or len(desc) == 0:
            continue
        distances = np.sum((desc[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        words = np.argmin(distances, axis=1)
        hist = np.bincount(words, minlength=vocab_size).astype(np.float32)
        norm = np.linalg.norm(hist)
        if norm > 0:
            hist /= norm
        histograms[idx] = hist

    return histograms


def label_from_path(path_str: str) -> str | None:
    name = Path(path_str).name
    if "-" not in name:
        return None
    return name.split("-", 1)[0].lower()


def retrieval_results(
    base_hist: np.ndarray,
    query_hist: np.ndarray,
    base_paths: list[str],
    query_paths: list[str],
    topk: int,
) -> list[dict]:
    similarity = query_hist @ base_hist.T
    k = min(topk, base_hist.shape[0])
    topk_indices = np.argpartition(-similarity, kth=k - 1, axis=1)[:, :k]

    results = []
    for row in range(len(query_paths)):
        indices = topk_indices[row]
        scores = similarity[row, indices]
        order = np.argsort(-scores)
        indices = indices[order]
        scores = scores[order]
        results.append(
            {
                "query_file": query_paths[row],
                "retrieved_files": [base_paths[i] for i in indices.tolist()],
                "scores": [round(float(x), 6) for x in scores.tolist()],
            }
        )
    return results


def evaluate(records: list[dict]) -> dict:
    topks = (20, 40, 60)
    overall = {k: [] for k in topks}
    per_class = {}

    for rec in records:
        query_label = label_from_path(rec["query_file"])
        if query_label is None:
            continue
        per_class.setdefault(query_label, {k: [] for k in topks})
        for k in topks:
            retrieved = rec["retrieved_files"][:k]
            hits = sum(1 for item in retrieved if label_from_path(item) == query_label)
            score = hits / k
            overall[k].append(score)
            per_class[query_label][k].append(score)

    def avg(values: list[float]) -> float:
        return round(sum(values) / len(values), 6) if values else 0.0

    return {
        "overall": {f"P@{k}": avg(v) for k, v in overall.items()},
        "per_class": {
            cls: {f"P@{k}": avg(v) for k, v in scores.items()}
            for cls, scores in sorted(per_class.items())
        },
        "num_queries": len(records),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-size", type=int, default=320)
    parser.add_argument("--nfeatures", type=int, default=256)
    parser.add_argument("--vocab-size", type=int, default=256)
    parser.add_argument("--topk", type=int, default=60)
    parser.add_argument("--max-vocab-images", type=int, default=1200)
    parser.add_argument("--max-desc-per-image", type=int, default=64)
    parser.add_argument("--limit-base", type=int, default=None)
    parser.add_argument("--limit-query", type=int, default=None)
    parser.add_argument("--kmeans-iters", type=int, default=40)
    return parser.parse_args()


def save_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)

    base_manifest = load_manifest(ARTIFACT_ROOT / "base_manifest.json")
    query_manifest = load_manifest(ARTIFACT_ROOT / "query_manifest.json")
    if args.limit_base is not None:
        base_manifest = base_manifest[:args.limit_base]
    if args.limit_query is not None:
        query_manifest = query_manifest[:args.limit_query]

    print("extracting base descriptors...")
    base_descs, base_paths = extract_descriptors(
        manifest=base_manifest,
        image_root=DATA_ROOT,
        image_size=args.image_size,
        nfeatures=args.nfeatures,
    )
    print("extracting query descriptors...")
    query_descs, query_paths = extract_descriptors(
        manifest=query_manifest,
        image_root=DATA_ROOT,
        image_size=args.image_size,
        nfeatures=args.nfeatures,
    )

    print("training visual vocabulary...")
    bank = sample_descriptor_bank(
        descriptors=base_descs,
        max_images=args.max_vocab_images,
        max_desc_per_image=args.max_desc_per_image,
    )
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        args.kmeans_iters,
        0.01,
    )
    _, _, centers = cv2.kmeans(
        data=np.asarray(bank, dtype=np.float32),
        K=args.vocab_size,
        bestLabels=None,
        criteria=criteria,
        attempts=3,
        flags=cv2.KMEANS_PP_CENTERS,
    )

    print("building histograms...")
    base_hist = descriptors_to_histograms(base_descs, centers, args.vocab_size)
    query_hist = descriptors_to_histograms(query_descs, centers, args.vocab_size)

    np.save(ARTIFACT_ROOT / "opencv_bow_base_hist.npy", base_hist)
    np.save(ARTIFACT_ROOT / "opencv_bow_query_hist.npy", query_hist)

    results = retrieval_results(
        base_hist=base_hist,
        query_hist=query_hist,
        base_paths=base_paths,
        query_paths=query_paths,
        topk=args.topk,
    )
    result_path = ARTIFACT_ROOT / f"opencv_bow_top{args.topk}_results.json"
    eval_path = ARTIFACT_ROOT / f"opencv_bow_top{args.topk}_results_eval.json"
    save_json(result_path, results)
    summary = evaluate(results)
    save_json(eval_path, summary)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"results saved to: {result_path}")
    print(f"eval saved to: {eval_path}")


if __name__ == "__main__":
    main()
