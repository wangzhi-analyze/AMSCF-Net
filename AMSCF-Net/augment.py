# Ultralytics YOLO 🚀, AGPL-3.0 license
"""Offline data augmentation for the rice disease training set.

The augmentation follows Section 2.2 of the paper ("Data Preprocessing"):

1. Random optical transformations: brightness/contrast (±0.2), saturation
   in [0.8, 1.2], hue ±10°, optional gamma correction in [0.8, 1.2].
2. Random geometric transformations: rotation in [-20°, 20°], scaling in
   [0.8, 1.2], translation in [-0.1, 0.1] of image width/height, and
   occasional perspective warping with corner displacements in [0.02, 0.08].
3. Noise injection: Gaussian noise (sigma in [5, 20], 0-255) or
   salt-and-pepper noise (density in [0.001, 0.01]), optionally followed by a
   3 x 3 Gaussian blur.
4. Constrained random erasing: area ratio in [0.02, 0.10], aspect ratio in
   [0.3, 3.3]; a candidate region is accepted only if its IoU with every
   lesion box is below 0.2 and at least 70% of every lesion box remains
   visible, otherwise a new region is sampled.

For every original training image, `--variants` (default 5) augmented copies
are written next to the originals as `<stem>_aug<k>.jpg`, giving the sixfold
expansion reported in the paper (original + five variants). Only the training
split is processed.

YOLO labels are optional. If `<stem>.txt` label files are found (next to the
images or in a sibling `labels/` directory), the boxes are transformed together
with the image and the constrained random erasing checks them; otherwise the
images are augmented without boxes.

Example:
    python augment.py --source data/datasets/train
"""

import argparse
import math
import random
import re
from pathlib import Path

import cv2
import numpy as np

IMG_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
AUG_PATTERN = re.compile(r'_aug\d+$')


# ---------------------------------------------------------------------------
# Optical transformations
# ---------------------------------------------------------------------------
def optical_transform(img, rng):
    """Brightness/contrast (±0.2), saturation [0.8, 1.2], hue ±10°, optional gamma [0.8, 1.2]."""
    out = img.astype(np.float32) * rng.uniform(0.8, 1.2) + rng.uniform(-0.2, 0.2) * 255.0
    out = np.clip(out, 0, 255).astype(np.uint8)

    hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.8, 1.2), 0, 255)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-10.0, 10.0) / 2.0) % 180.0  # OpenCV hue is 0-180 for 0-360 deg
    out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    if rng.random() < 0.5:  # optional gamma correction
        gamma = rng.uniform(0.8, 1.2)
        out = 255.0 * (np.clip(out, 0, 255) / 255.0) ** (1.0 / gamma)
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# Geometric transformations (boxes are YOLO format: cls, cx, cy, w, h)
# ---------------------------------------------------------------------------
def transform_boxes(boxes, m3, w, h):
    """Transform normalized YOLO boxes with a 3x3 perspective matrix."""
    out = []
    for cls_id, cx, cy, bw, bh in boxes:
        x1, y1 = (cx - bw / 2.0) * w, (cy - bh / 2.0) * h
        x2, y2 = (cx + bw / 2.0) * w, (cy + bh / 2.0) * h
        pts = np.float32([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]])
        pts = cv2.perspectiveTransform(pts, m3).reshape(-1, 2)
        nx1, ny1 = pts.min(axis=0)
        nx2, ny2 = pts.max(axis=0)
        nx1, nx2 = np.clip([nx1, nx2], 0, w)
        ny1, ny2 = np.clip([ny1, ny2], 0, h)
        if nx2 - nx1 < 2 or ny2 - ny1 < 2:
            continue
        out.append((cls_id, (nx1 + nx2) / 2.0 / w, (ny1 + ny2) / 2.0 / h, (nx2 - nx1) / w, (ny2 - ny1) / h))
    return out


def geometric_transform(img, boxes, rng):
    """Rotation [-20°, 20°], scaling [0.8, 1.2], translation [-0.1, 0.1], occasional perspective warping."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rng.uniform(-20.0, 20.0), rng.uniform(0.8, 1.2))
    m[0, 2] += rng.uniform(-0.1, 0.1) * w
    m[1, 2] += rng.uniform(-0.1, 0.1) * h
    m3 = np.vstack([m, [0.0, 0.0, 1.0]])

    if rng.random() < 0.5:  # occasional perspective warping
        s = rng.uniform(0.02, 0.08)
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = src + np.float32([[rng.uniform(-s, s) * w, rng.uniform(-s, s) * h] for _ in range(4)])
        m3 = cv2.getPerspectiveTransform(src, dst) @ m3

    out = cv2.warpPerspective(img, m3, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out, transform_boxes(boxes, m3, w, h)


# ---------------------------------------------------------------------------
# Noise injection
# ---------------------------------------------------------------------------
def noise_transform(img, rng, np_rng):
    """Gaussian noise (sigma 5-20) or salt-and-pepper noise (density 0.001-0.01), optional 3x3 blur."""
    out = img.astype(np.float32)
    if rng.random() < 0.5:
        out = np.clip(out + np_rng.normal(0.0, rng.uniform(5.0, 20.0), out.shape), 0, 255)
    else:
        density = rng.uniform(0.001, 0.01)
        rnd = np_rng.random(out.shape[:2])
        out[rnd < density / 2.0] = 0
        out[rnd > 1.0 - density / 2.0] = 255
    out = out.astype(np.uint8)
    if rng.random() < 0.5:  # optional 3 x 3 Gaussian blur
        out = cv2.GaussianBlur(out, (3, 3), 0)
    return out


# ---------------------------------------------------------------------------
# Constrained random erasing
# ---------------------------------------------------------------------------
def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _visible(box, rect):
    """Fraction of the box that is not covered by the erased rectangle."""
    ix1, iy1 = max(box[0], rect[0]), max(box[1], rect[1])
    ix2, iy2 = min(box[2], rect[2]), min(box[3], rect[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1e-6, (box[2] - box[0]) * (box[3] - box[1]))
    return 1.0 - inter / area


def constrained_erasing(img, boxes, rng, np_rng, max_tries=100):
    """Random erasing with area [0.02, 0.10], aspect [0.3, 3.3] and the lesion-box constraints."""
    h, w = img.shape[:2]
    abs_boxes = [((cx - bw / 2.0) * w, (cy - bh / 2.0) * h, (cx + bw / 2.0) * w, (cy + bh / 2.0) * h)
                 for _, cx, cy, bw, bh in boxes]

    for _ in range(max_tries):
        area = rng.uniform(0.02, 0.10) * h * w
        aspect = rng.uniform(0.3, 3.3)
        eh = int(round(math.sqrt(area / aspect)))
        ew = int(round(math.sqrt(area * aspect)))
        if eh < 1 or ew < 1 or eh > h or ew > w:
            continue
        y1 = rng.randint(0, h - eh)
        x1 = rng.randint(0, w - ew)
        rect = (x1, y1, x1 + ew, y1 + eh)
        if any(_iou(rect, b) >= 0.2 or _visible(b, rect) < 0.7 for b in abs_boxes):
            continue
        img[y1:y1 + eh, x1:x1 + ew] = 0
        break
    return img


# ---------------------------------------------------------------------------
# YOLO labels
# ---------------------------------------------------------------------------
def load_labels(path):
    boxes = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        parts = line.split()
        if len(parts) >= 5:
            boxes.append((int(float(parts[0])), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
    return boxes


def save_labels(path, boxes):
    lines = [f'{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}' for c, cx, cy, bw, bh in boxes]
    Path(path).write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')


def find_label(img_path, labels_dir):
    """Return the YOLO label file of an image, or None if the image is unlabeled."""
    if labels_dir:
        p = Path(labels_dir) / f'{img_path.stem}.txt'
        return p if p.exists() else None
    for p in (img_path.with_suffix('.txt'),
              img_path.parent / 'labels' / f'{img_path.stem}.txt',
              img_path.parent.parent / 'labels' / f'{img_path.stem}.txt'):
        if p.exists():
            return p
    return None


# ---------------------------------------------------------------------------
def augment_image(img, boxes, rng, np_rng):
    """Apply the four augmentation steps in the order of the paper."""
    img = optical_transform(img, rng)
    img, boxes = geometric_transform(img, boxes, rng)
    img = noise_transform(img, rng, np_rng)
    img = constrained_erasing(img, boxes, rng, np_rng)
    return img, boxes


def main():
    parser = argparse.ArgumentParser(description='Offline augmentation following the paper (Section 2.2).')
    parser.add_argument('--source', default='data/datasets/train', help='directory with the original training images')
    parser.add_argument('--variants', type=int, default=5, help='augmented variants per image (paper: 5)')
    parser.add_argument('--seed', type=int, default=42, help='random seed')
    parser.add_argument('--suffix', default='_aug', help='output suffix: <stem><suffix><k>.jpg')
    parser.add_argument('--labels', default=None, help='directory with YOLO labels (default: auto-detect)')
    parser.add_argument('--quality', type=int, default=95, help='JPEG quality')
    args = parser.parse_args()

    source = Path(args.source)
    if not source.is_dir():
        raise SystemExit(f'Source directory not found: {source}')

    images = sorted(p for p in source.iterdir()
                    if p.is_file() and p.suffix.lower() in IMG_EXTENSIONS and not AUG_PATTERN.search(p.stem))
    if not images:
        raise SystemExit(f'No original images found in {source}')

    created = 0
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f'WARNING: cannot read {img_path}, skipped')
            continue
        label_path = find_label(img_path, args.labels)
        boxes = load_labels(label_path) if label_path else []
        for k in range(1, args.variants + 1):
            rng = random.Random(f'{args.seed}:{img_path.stem}:{k}')
            np_rng = np.random.default_rng(rng.randrange(2 ** 32))
            aug_img, aug_boxes = augment_image(img, boxes, rng, np_rng)
            cv2.imwrite(str(source / f'{img_path.stem}{args.suffix}{k}{img_path.suffix}'), aug_img,
                        [int(cv2.IMWRITE_JPEG_QUALITY), args.quality])
            if label_path:
                save_labels(label_path.parent / f'{img_path.stem}{args.suffix}{k}.txt', aug_boxes)
            created += 1
    print(f'Done: {len(images)} original images -> {created} augmented images in {source}')


if __name__ == '__main__':
    main()
