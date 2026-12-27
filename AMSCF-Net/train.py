# Ultralytics YOLO 🚀, AGPL-3.0 license
"""Train AMSCF-Net (or a baseline / ablation variant) on the rice disease dataset.

Example:
    python train.py --model ultralytics/cfg/models/rt-detr/rtdetr-AMSCF-Net.yaml \
                    --data data/rice.yaml --epochs 300 --batch 8 --imgsz 640

Training settings follow the paper: SGD, lr0=0.01, momentum=0.937, weight decay=5e-4,
300 epochs, input size 640 x 640.
"""

import argparse

from ultralytics import RTDETR


def parse_args():
    parser = argparse.ArgumentParser(description='Train an AMSCF-Net model.')
    parser.add_argument('--model', type=str, default='ultralytics/cfg/models/rt-detr/rtdetr-AMSCF-Net.yaml',
                        help='model yaml (e.g. rtdetr-AMSCF-Net.yaml) or pretrained .pt')
    parser.add_argument('--data', type=str, default='data/rice.yaml', help='dataset yaml')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--lr0', type=float, default=0.01)
    parser.add_argument('--momentum', type=float, default=0.937)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--optimizer', type=str, default='SGD')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='', help="'0', '0,1', or empty for auto")
    parser.add_argument('--project', type=str, default='runs/train')
    parser.add_argument('--name', type=str, default='amscf')
    parser.add_argument('--cache', action='store_true', help='cache images in RAM for faster training')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    model = RTDETR(args.model)
    model.train(data=args.data,
                imgsz=args.imgsz,
                epochs=args.epochs,
                batch=args.batch,
                lr0=args.lr0,
                momentum=args.momentum,
                weight_decay=args.weight_decay,
                optimizer=args.optimizer,
                workers=args.workers,
                device=args.device,
                project=args.project,
                name=args.name,
                cache=args.cache)
