# Ultralytics YOLO 🚀, AGPL-3.0 license
"""Validate a trained model and print accuracy, speed and complexity.

Example:
    python val.py --model runs/train/amscf/weights/best.pt --data data/rice.yaml --split test
"""

import argparse
import os

import numpy as np

from ultralytics import RTDETR
from ultralytics.utils.torch_utils import model_info


def get_weight_size(path):
    """Return the model file size in MB."""
    return f'{os.stat(path).st_size / 1024 / 1024:.1f}'


def parse_args():
    parser = argparse.ArgumentParser(description='Validate an AMSCF-Net model.')
    parser.add_argument('--model', type=str, default='runs/train/amscf/weights/best.pt', help='trained weights (.pt)')
    parser.add_argument('--data', type=str, default='data/rice.yaml', help='dataset yaml')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--split', type=str, default='val', help='train / val / test')
    parser.add_argument('--device', type=str, default='')
    parser.add_argument('--project', type=str, default='runs/val')
    parser.add_argument('--name', type=str, default='amscf')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    model = RTDETR(args.model)
    result = model.val(data=args.data,
                       split=args.split,
                       imgsz=args.imgsz,
                       batch=args.batch,
                       workers=args.workers,
                       device=args.device,
                       project=args.project,
                       name=args.name)

    # Complexity (parameters, GFLOPs at 640 x 640)
    n_l, n_p, n_g, flops = model_info(model.model)

    # Speed (milliseconds per image)
    t_pre = result.speed['preprocess']
    t_inf = result.speed['inference']
    t_post = result.speed['postprocess']
    fps = 1000.0 / max(t_inf, 1e-9)

    print('-' * 78)
    print(f'Precision (B)  : {result.results_dict["metrics/precision(B)"]:.1f} %')
    print(f'Recall (B)     : {result.results_dict["metrics/recall(B)"]:.1f} %')
    print(f'mAP@0.5        : {result.results_dict["metrics/mAP50(B)"] * 100:.1f} %')
    print(f'mAP@0.5:0.95   : {result.results_dict["metrics/mAP50-95(B)"] * 100:.1f} %')
    print(f'FPS (inference): {fps:.1f}')
    print(f'Params         : {n_p / 1e6:.1f} M')
    print(f'FLOPs          : {flops:.1f} G')
    print(f'Model size     : {get_weight_size(args.model)} MB')
    print(f'Per-image time : preprocess {t_pre:.3f} ms, inference {t_inf:.3f} ms, postprocess {t_post:.3f} ms')
    print('-' * 78)
