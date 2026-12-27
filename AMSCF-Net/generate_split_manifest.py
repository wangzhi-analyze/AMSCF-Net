#!/usr/bin/env python
"""Build a per-original-image split manifest for the AMSCF-Net rice dataset.

The manifest contains one row per original image (not per augmented image) and
records its split, class, size, number of boxes, MD5, and 64-bit perceptual
hash. It also writes a per-class summary and checks the counts against the
numbers reported in the current manuscript.

Expected layout (either of these works):
    dataset/images/{train,val,test}/*.jpg
    dataset/labels/{train,val,test}/*.txt

or:
    dataset/{train,val,test}/images/*.jpg
    dataset/{train,val,test}/labels/*.txt

or (labels next to the images):
    dataset/{train,val,test}/*.jpg
    dataset/{train,val,test}/labels/*.txt

Run:
    python generate_split_manifest.py --root data/datasets --out splits/split_manifest.csv
"""

import argparse
import csv
import hashlib
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
AUG_RE = re.compile(r"_aug\d+$", re.IGNORECASE)
CLASS_NAMES = [
    "bacterial blight",
    "leaf streak",
    "rice blast",
    "false smut",
    "sheath blight",
    "rice tungro disease",
]

# Counts implied by Table 1: original images and original-level boxes.
EXPECTED = {
    "bacterial blight": {"train": 459, "val": 57, "test": 57,
                         "train_boxes": 619, "val_boxes": 76, "test_boxes": 79},
    "leaf streak": {"train": 528, "val": 66, "test": 66,
                    "train_boxes": 792, "val_boxes": 98, "test_boxes": 101},
    "rice blast": {"train": 491, "val": 61, "test": 62,
                   "train_boxes": 835, "val_boxes": 103, "test_boxes": 108},
    "false smut": {"train": 745, "val": 93, "test": 93,
                   "train_boxes": 931, "val_boxes": 115, "test_boxes": 119},
    "sheath blight": {"train": 393, "val": 49, "test": 49,
                      "train_boxes": 570, "val_boxes": 70, "test_boxes": 73},
    "rice tungro disease": {"train": 635, "val": 80, "test": 80,
                            "train_boxes": 762, "val_boxes": 95, "test_boxes": 99},
}


def md5_file(path):
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def perceptual_hash(path, hash_size=8):
    """64-bit DCT perceptual hash (hex string)."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"cannot read image: {path}")
    img = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(img)
    low = dct[:hash_size, :hash_size].flatten()
    median = np.median(low[1:])
    bits = "".join("1" if value > median else "0" for value in low)
    return f"{int(bits, 2):0{len(bits) // 4}x}"


def find_split_dirs(root, split):
    candidates = [
        (root / "images" / split, root / "labels" / split),
        (root / split / "images", root / split / "labels"),
        (root / split, root / split / "labels"),
    ]
    for img_dir, lab_dir in candidates:
        if img_dir.is_dir():
            return img_dir, lab_dir
    return None, None


def read_label(label_path, class_names):
    if label_path is None or not label_path.is_file():
        return 0, [], False
    boxes = 0
    class_ids = set()
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 5:
            boxes += 1
            try:
                class_ids.add(int(float(parts[0])))
            except ValueError:
                pass
    names = [class_names[i] if 0 <= i < len(class_names) else f"class_{i}"
             for i in sorted(class_ids)]
    return boxes, names, True


def main():
    parser = argparse.ArgumentParser(description="Generate AMSCF-Net split manifest.")
    parser.add_argument("--root", required=True, help="dataset root (containing images/labels or split folders)")
    parser.add_argument("--out", default="split_manifest.csv", help="output manifest CSV")
    parser.add_argument("--summary", default="split_manifest_summary.csv", help="output summary CSV")
    parser.add_argument("--report", default="split_manifest_report.txt", help="output validation report")
    parser.add_argument("--class-names", default=",".join(CLASS_NAMES),
                        help="comma-separated class names in label-ID order")
    args = parser.parse_args()

    root = Path(args.root)
    class_names = [x.strip() for x in args.class_names.split(",")]
    rows = []
    skipped_aug = 0
    missing_labels = 0
    mixed_class_images = 0

    for split in ("train", "val", "test"):
        img_dir, lab_dir = find_split_dirs(root, split)
        if img_dir is None:
            print(f"ERROR: no image directory found for split '{split}' under {root}", file=sys.stderr)
            return 2
        images = sorted(p for p in img_dir.iterdir()
                        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        originals = []
        for p in images:
            if AUG_RE.search(p.stem):
                skipped_aug += 1
                continue
            originals.append(p)

        for p in originals:
            label_path = lab_dir / f"{p.stem}.txt" if lab_dir else None
            if label_path is None or not label_path.is_file():
                alt_label = p.with_suffix(".txt")
                if alt_label.is_file():
                    label_path = alt_label
            n_boxes, names, has_label = read_label(label_path, class_names)
            if not has_label:
                missing_labels += 1
            if len(names) > 1:
                mixed_class_images += 1
            cls = ";".join(names) if names else ""
            img = cv2.imread(str(p))
            if img is None:
                print(f"ERROR: cannot read {p}", file=sys.stderr)
                return 2
            h, w = img.shape[:2]
            rows.append({
                "image_id": f"{len(rows) + 1:06d}",
                "final_file": p.name,
                "original_file": "",
                "class": cls,
                "split": split,
                "width": w,
                "height": h,
                "n_boxes": n_boxes,
                "md5": md5_file(p),
                "pHash": perceptual_hash(p),
                "capture_date": "",
                "group_id": "",
                "notes": "" if has_label else "MISSING_LABEL",
            })

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["image_id", "final_file", "original_file", "class", "split",
                  "width", "height", "n_boxes", "md5", "pHash",
                  "capture_date", "group_id", "notes"]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary_counts = defaultdict(lambda: defaultdict(int))
    summary_boxes = defaultdict(lambda: defaultdict(int))
    for row in rows:
        cls = row["class"] or "(unlabeled)"
        summary_counts[cls][row["split"]] += 1
        summary_boxes[cls][row["split"]] += int(row["n_boxes"])

    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    class_order = [name for name in class_names if name in summary_counts]
    class_order += sorted(set(summary_counts) - set(class_order))
    for cls in class_order:
        item = {
            "class": cls,
            "train_images": summary_counts[cls]["train"],
            "val_images": summary_counts[cls]["val"],
            "test_images": summary_counts[cls]["test"],
            "total_images": sum(summary_counts[cls].values()),
            "train_original_boxes": summary_boxes[cls]["train"],
            "val_boxes": summary_boxes[cls]["val"],
            "test_boxes": summary_boxes[cls]["test"],
            "total_original_boxes": sum(summary_boxes[cls].values()),
        }
        summary_rows.append(item)
    summary_rows.append({
        "class": "Total",
        "train_images": sum(r["train_images"] for r in summary_rows),
        "val_images": sum(r["val_images"] for r in summary_rows),
        "test_images": sum(r["test_images"] for r in summary_rows),
        "total_images": sum(r["total_images"] for r in summary_rows),
        "train_original_boxes": sum(r["train_original_boxes"] for r in summary_rows),
        "val_boxes": sum(r["val_boxes"] for r in summary_rows),
        "test_boxes": sum(r["test_boxes"] for r in summary_rows),
        "total_original_boxes": sum(r["total_original_boxes"] for r in summary_rows),
    })
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "class", "train_images", "val_images", "test_images", "total_images",
            "train_original_boxes", "val_boxes", "test_boxes", "total_original_boxes"])
        writer.writeheader()
        writer.writerows(summary_rows)

    # Validation checks
    lines = []
    lines.append(f"total original images: {len(rows)} (expected 4064)")
    lines.append(f"train/val/test: {sum(r['split'] == 'train' for r in rows)}/"
                 f"{sum(r['split'] == 'val' for r in rows)}/"
                 f"{sum(r['split'] == 'test' for r in rows)} (expected 3251/406/407)")
    lines.append(f"augmented images skipped: {skipped_aug}")
    lines.append(f"images with missing labels: {missing_labels}")
    lines.append(f"images with more than one class id: {mixed_class_images}")

    errors = []
    if len(rows) != 4064:
        errors.append("total number of original images is not 4064")
    if sum(r["split"] == "train" for r in rows) != 3251:
        errors.append("train image count is not 3251")
    if sum(r["split"] == "val" for r in rows) != 406:
        errors.append("val image count is not 406")
    if sum(r["split"] == "test" for r in rows) != 407:
        errors.append("test image count is not 407")
    for cls, exp in EXPECTED.items():
        if summary_counts[cls]["train"] != exp["train"] or \
           summary_counts[cls]["val"] != exp["val"] or \
           summary_counts[cls]["test"] != exp["test"]:
            errors.append(f"image counts differ for {cls}")
        if summary_boxes[cls]["train"] != exp["train_boxes"] or \
           summary_boxes[cls]["val"] != exp["val_boxes"] or \
           summary_boxes[cls]["test"] != exp["test_boxes"]:
            errors.append(f"box counts differ for {cls}")

    md5_to_splits = defaultdict(set)
    for row in rows:
        md5_to_splits[row["md5"]].add(row["split"])
    cross_split_md5 = [h for h, s in md5_to_splits.items() if len(s) > 1]
    if cross_split_md5:
        errors.append(f"{len(cross_split_md5)} MD5 hashes occur in more than one split")
    if any("_aug" in row["final_file"] for row in rows):
        errors.append("augmented file found in original-image manifest")

    lines.append("status: " + ("PASS" if not errors else "CHECK"))
    for error in errors:
        lines.append("  - " + error)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))
    print(f"manifest: {out_path}")
    print(f"summary : {summary_path}")
    print(f"report  : {report_path}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
