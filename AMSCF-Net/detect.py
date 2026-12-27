# Ultralytics YOLO 🚀, AGPL-3.0 license
"""Run detection with a trained AMSCF-Net model.

Example:
    python detect.py --model runs/train/amscf/weights/best.pt --source datasets/rice/images/test
"""

import argparse

from ultralytics import RTDETR


def parse_args():
    parser = argparse.ArgumentParser(description='Predict with an AMSCF-Net model.')
    parser.add_argument('--model', type=str, default='runs/train/amscf/weights/best.pt', help='trained weights (.pt)')
    parser.add_argument('--source', type=str, default='datasets/rice/images/test',
                        help='image / directory / video / camera id')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--conf', type=float, default=0.25)
    parser.add_argument('--iou', type=float, default=0.7)
    parser.add_argument('--device', type=str, default='')
    parser.add_argument('--project', type=str, default='runs/detect')
    parser.add_argument('--name', type=str, default='amscf')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    model = RTDETR(args.model)
    model.predict(source=args.source,
                  imgsz=args.imgsz,
                  conf=args.conf,
                  iou=args.iou,
                  device=args.device,
                  project=args.project,
                  name=args.name,
                  save=True)
