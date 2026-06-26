#!/usr/bin/env python3
"""Run a DINOv2 retrieval baseline on the experiment dataset."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "交大视觉印象数据集2026" / "image_retrieval"
THIRD_PARTY_DINO = ROOT / "third_party" / "dinov2-main"
ARTIFACT_ROOT = ROOT / "repro" / "artifacts" / "retrieval"


class ManifestDataset(Dataset):
    def __init__(self, manifest: list[dict], image_root: Path, image_size: int) -> None:
        self.manifest = manifest
        self.image_root = image_root
        self.transform = transforms.Compose(
            [
                transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.CenterCrop(image_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

    def __len__(self) -> int:
        return len(self.manifest)

    def __getitem__(self, index: int):
        item = self.manifest[index]
        image_path = self.image_root / item["relative_path"]
        image = Image.open(image_path).convert("RGB")
        return self.transform(image), item["relative_path"]


def load_manifest(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def filter_readable_manifest(manifest: list[dict], image_root: Path) -> list[dict]:
    readable = []
    dropped = 0
    for item in manifest:
        image_path = image_root / item["relative_path"]
        try:
            with Image.open(image_path) as image:
                image.verify()
            readable.append(item)
        except Exception as exc:
            dropped += 1
            print(f"skip unreadable image: {image_path} ({exc})")
    print(f"readable images: {len(readable)} / {len(manifest)}")
    if dropped:
        print(f"dropped unreadable images: {dropped}")
    return readable


def build_model(repo_dir: Path, model_name: str, device: torch.device) -> torch.nn.Module:
    sys.path.insert(0, str(repo_dir))
    model = torch.hub.load(str(repo_dir), model_name, source="local")
    model.eval()
    model.to(device)
    return model


@torch.inference_mode()
def extract_features(
    model: torch.nn.Module,
    manifest: list[dict],
    image_root: Path,
    batch_size: int,
    image_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, list[str]]:
    dataset = ManifestDataset(manifest, image_root, image_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    feature_batches = []
    path_list = []
    for images, paths in tqdm(loader, desc="extract", leave=False):
        images = images.to(device)
        feats = model(images)
        feats = F.normalize(feats, dim=1)
        feature_batches.append(feats.cpu())
        path_list.extend(list(paths))

    return torch.cat(feature_batches, dim=0), path_list


def retrieval_results(
    base_features: torch.Tensor,
    query_features: torch.Tensor,
    base_paths: list[str],
    query_paths: list[str],
    topk: int,
) -> list[dict]:
    similarity = query_features @ base_features.T
    k = min(topk, base_features.shape[0])
    topk_scores, topk_indices = torch.topk(similarity, k=k, dim=1)

    results = []
    for row in range(len(query_paths)):
        indices = topk_indices[row].tolist()
        scores = topk_scores[row].tolist()
        retrieved_files = [base_paths[i] for i in indices]
        results.append(
            {
                "query_file": query_paths[row],
                "retrieved_files": retrieved_files,
                "scores": [round(float(x), 6) for x in scores],
            }
        )
    return results


def label_from_path(path_str: str) -> str | None:
    name = Path(path_str).name
    if "-" not in name:
        return None
    return name.split("-", 1)[0].lower()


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


def save_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="dinov2_vitb14")
    parser.add_argument("--image-size", type=int, default=448)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--topk", type=int, default=60)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--allow-mps-fallback",
        action="store_true",
        help="Enable CPU fallback for unsupported MPS ops.",
    )
    parser.add_argument("--limit-base", type=int, default=None)
    parser.add_argument("--limit-query", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)

    if args.device.startswith("mps") and args.allow_mps_fallback:
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

    base_manifest = load_manifest(ARTIFACT_ROOT / "base_manifest.json")
    query_manifest = load_manifest(ARTIFACT_ROOT / "query_manifest.json")
    if args.limit_base is not None:
        base_manifest = base_manifest[:args.limit_base]
    if args.limit_query is not None:
        query_manifest = query_manifest[:args.limit_query]

    print("filtering readable base images...")
    base_manifest = filter_readable_manifest(base_manifest, DATA_ROOT)
    print("filtering readable query images...")
    query_manifest = filter_readable_manifest(query_manifest, DATA_ROOT)

    device = torch.device(args.device)
    model = build_model(THIRD_PARTY_DINO, args.model_name, device)

    print(f"device: {device}")
    print(f"model: {args.model_name}")
    print("extracting base features...")
    base_features, base_paths = extract_features(
        model=model,
        manifest=base_manifest,
        image_root=DATA_ROOT,
        batch_size=args.batch_size,
        image_size=args.image_size,
        device=device,
    )

    print("extracting query features...")
    query_features, query_paths = extract_features(
        model=model,
        manifest=query_manifest,
        image_root=DATA_ROOT,
        batch_size=args.batch_size,
        image_size=args.image_size,
        device=device,
    )

    prefix = f"{args.model_name}"
    torch.save(base_features, ARTIFACT_ROOT / f"{prefix}_base_features.pt")
    torch.save(query_features, ARTIFACT_ROOT / f"{prefix}_query_features.pt")

    results = retrieval_results(
        base_features=base_features,
        query_features=query_features,
        base_paths=base_paths,
        query_paths=query_paths,
        topk=args.topk,
    )
    result_path = ARTIFACT_ROOT / f"{prefix}_top{args.topk}_results.json"
    eval_path = ARTIFACT_ROOT / f"{prefix}_top{args.topk}_results_eval.json"
    save_json(result_path, results)
    summary = evaluate(results)
    save_json(eval_path, summary)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"results saved to: {result_path}")
    print(f"eval saved to: {eval_path}")


if __name__ == "__main__":
    main()
