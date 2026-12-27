# Ultralytics YOLO 🚀, AGPL-3.0 license
"""Export a trained AMSCF-Net model to ONNX (or another supported format).

Example:
    python export.py --model runs/train/amscf/weights/best.pt --format onnx
"""

import argparse

from ultralytics import RTDETR


def parse_args():
    parser = argparse.ArgumentParser(description='Export an AMSCF-Net model.')
    parser.add_argument('--model', type=str, default='runs/train/amscf/weights/best.pt', help='trained weights (.pt)')
    parser.add_argument('--format', type=str, default='onnx', help='onnx / engine / openvino / torchscript ...')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--simplify', action='store_true', help='simplify the ONNX graph')
    parser.add_argument('--opset', type=int, default=12)
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    model = RTDETR(args.model)
    model.export(format=args.format, imgsz=args.imgsz, simplify=args.simplify, opset=args.opset)
