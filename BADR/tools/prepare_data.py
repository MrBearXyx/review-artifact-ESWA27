"""Materialize the paper's image order and COCO boxes from the user's classroom datasets."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import tempfile

from release_io import atomic_json, read_json, sha256

PROTOCOL = Path(__file__).resolve().parents[1] / "protocol"


def yolo_rows(path, width, height, num_classes):
    boxes = []
    seen = set()
    for line in path.read_text().splitlines() if path.is_file() else ():
        if not line.strip():
            continue
        values = line.split()
        category = int(float(values[0])) + 1
        cx, cy, bw, bh = map(float, values[1:5])
        cx, cy, bw, bh = cx*width, cy*height, bw*width, bh*height
        x, y = max(0.0, cx - bw/2), max(0.0, cy - bh/2)
        bw, bh = min(bw, width-x), min(bh, height-y)
        identity = (category, x, y, bw, bh)
        if (category < 1 or category > num_classes or bw <= 0 or bh <= 0
                or not all(math.isfinite(n) for n in identity) or identity in seen):
            continue
        boxes.append([category, [x, y, bw, bh], bw*bh, 0])
        seen.add(identity)
    return boxes


def prepare(dataset, root, destination, frozen):
    root = root.resolve(strict=True)
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    categories = read_json(PROTOCOL / "classes.json")[dataset]
    names = [row["name"] for row in categories]
    manifest = {"datasets": {dataset: {"class_names": names, "num_classes": len(names), "splits": {}}}}
    with gzip.open(PROTOCOL / f"{dataset}_splits.csv.gz", "rt") as stream:
        rows = list(csv.DictReader(stream))
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage = Path(tmp) / "prepared"
        stage.mkdir()
        for split in ("train", "dev", "test"):
            images, annotations = [], []
            known = defaultdict(list)
            if frozen:
                data = read_json(frozen / f"{dataset}_{split}.json")
                if sorted(data["categories"], key=lambda r: r["id"]) != categories:
                    raise ValueError(f"Categories differ in {dataset}/{split}")
                for a in data["annotations"]:
                    known[a["image_id"]].append([a["category_id"], a["bbox"], a["area"], a["iscrowd"]])
            for row in rows:
                if row["split"] != split:
                    continue
                rel = Path(row["relative_file"])
                path = root / rel
                idx, width, height = map(int, [row["image_id"], row["width"], row["height"]])
                if sha256(path) != row["image_sha256"]:
                    raise ValueError(f"Image bytes differ: {rel}")
                label = root / "labels" / rel.parent.name / (rel.stem + ".txt")
                boxes = known[idx] if frozen else yolo_rows(label, width, height, len(categories))
                encoded = json.dumps(boxes, separators=(",", ":")).encode()
                if hashlib.sha256(encoded).hexdigest() != row["boxes_sha256"]:
                    raise ValueError(f"Box annotations differ from the paper: {split}/{idx} ({rel})")
                images.append({"id": idx, "file_name": rel.as_posix(), "width": width,
                               "height": height, "badr_group_id": row["group_id"]})
                for category, bbox, area, crowd in boxes:
                    annotations.append(dict(id=len(annotations)+1, image_id=idx,
                                            category_id=category, bbox=bbox, area=area, iscrowd=crowd))
            filename = split + ".json"
            atomic_json(stage / filename, dict(images=images, annotations=annotations,
                                             categories=categories, info={"dataset": dataset}))
            manifest["datasets"][dataset]["splits"][split] = {
                "json": str(destination / filename), "image_root": str(root), "sha256": sha256(stage / filename)}
            print(f"{dataset}/{split}: {len(images)} images, {len(annotations)} boxes", flush=True)
        atomic_json(stage / "manifest.json", manifest)
        stage.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("ccnu", "scb"), required=True)
    parser.add_argument("--root", type=Path, required=True, help="Dataset root containing images/ and labels/")
    parser.add_argument("--output", type=Path, required=True, help="New directory for rebuilt JSON files")
    parser.add_argument("--frozen-dir", type=Path, help="Optional original frozen COCO JSON directory, in place of YOLO labels")
    options = parser.parse_args()
    prepare(options.dataset, options.root, options.output, options.frozen_dir)
