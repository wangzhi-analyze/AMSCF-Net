# AMSCF-Net

**Adaptive Multi-Scale Contextual Fusion Network for Rice Disease Detection**

AMSCF-Net is a real-time object detector for rice disease detection. It is built on
[RT-DETR](https://github.com/lyuwenyu/RT-DETR) and integrates three modules:

* **C2f-PartialSFS** (backbone) - a parameter-efficient spatial-frequency feature extractor
  with PartialSFS bottlenecks and SFS-Conv blocks. In AMSCF-Net, the ResNet-18 backbone of
  RT-DETR is replaced as a whole by a CSP-style backbone built from C2f-PartialSFS blocks;
* **ASE-Encoder** (neck) - an integration of the existing ASSA, Mona and SEFN modules,
  replacing the AIFI encoder;
* **MS3D-Fusion** (feature fusion) - a scale-depth 3D fusion module built on dynamic
  resampling (DySample). It operates in parallel with the hybrid encoder, and its output is
  added to the encoder's P3 representation before the decoder.

The individual ASSA, Mona, SEFN, SFS-Conv and DySample modules are existing designs. The
combination of ASSA, Mona and SEFN is available as a ready-made encoder configuration in the
RT-DETR codebase; this repository adopts it as the ASE-Encoder. The new elements of
AMSCF-Net are the C2f-PartialSFS backbone replacement, the MS3D-Fusion branch, and their
joint integration with the existing ASE-Encoder.

The code is based on [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (v8.0.201)
customised for this work. The repository retains the Ultralytics components required for
training, validation and inference.

![Overall architecture](figures/architecture.png)

---

## 1. The three modules in AMSCF-Net

| Paper module | Role | Code class | Implementation | Model config |
|---|---|---|---|---|
| **C2f-PartialSFS** | Backbone feature extraction | `C2fPartialSFS` (`BottleneckPartialSFS`, `PartialSFS`, `SFSConv`) | `ultralytics/nn/extra_modules/partialsfs.py` | `rtdetr-C2f-PartialSFS.yaml` |
| **ASE-Encoder** | Intra-scale feature interaction (replaces AIFI) | `ASEEncoder` (`ASSA`, `Mona`, `SEFN`) | `ultralytics/nn/extra_modules/ase_encoder.py` | `rtdetr-ASE-Encoder.yaml` |
| **MS3D-Fusion** | Cross-scale feature fusion | `MS3DFusion` (`DySample`, `ZoomCat`, `Add`) | `ultralytics/nn/extra_modules/ms3d_fusion.py` | `rtdetr-MS3D-Fusion.yaml` |

C2f-PartialSFS and MS3D-Fusion are the new components in this work. The ASE-Encoder is an
integration of existing ASSA, Mona and SEFN modules; their individual designs are cited in
the paper and acknowledged below.

### C2f-PartialSFS

`C2fPartialSFS` keeps the C2f structure and replaces every bottleneck with a
`BottleneckPartialSFS` that contains two cascaded `PartialSFS` blocks. A `PartialSFS`
splits the channels into a processed branch (1/4 of the channels, fed into `SFSConv`)
and an identity branch. `SFSConv` consists of a Spatial Perception Unit (SPU), a
Frequency Perception Unit (FPU, fractional-order Gabor / FrFT filters) and a channel
selection unit (CSU) implemented by the gated fusion in `SFSConv.forward`.

![C2f-PartialSFS](figures/c2f_partialsfs.png)

### ASE-Encoder

`ASEEncoder` replaces the AIFI module in the neck. It combines the existing ASSA, Mona and
SEFN modules:

* `ASSA` - Adaptive Sparse Self-Attention (windowed dense + sparse attention with
  learnable relative position bias);
* `Mona` - Multi-cognitive Visual Adapter (two lightweight adapters, before and after
  the feed-forward network);
* `SEFN` - Spatially-Enhanced Feed-forward Network.

![ASE-Encoder](figures/ase_encoder.png)

### MS3D-Fusion

`MS3DFusion` takes three feature scales, aligns them with per-scale 1x1 convolutions
and two `DySample` upsamplers, stacks them along a new depth dimension, and processes
the resulting 3D tensor with `Conv3d (1x1x1) -> BatchNorm3d -> LeakyReLU -> MaxPool3d (3x1x1)`.
The max-pooling collapses the depth dimension from 3 to 1. The adaptive mechanism is the
content-adaptive offset field of `DySample`; the 3D convolution and max-pooling perform
scale-depth aggregation. `ZoomCat` is the scale-aware concatenation used in the neck of this
variant, and `Add` merges the fused feature with the FPN output.

![MS3D-Fusion](figures/ms3d_fusion.png)

---

## 2. Model configurations

All configs live in `ultralytics/cfg/models/rt-detr/`.

| Config file | C2f-PartialSFS | ASE-Encoder | MS3D-Fusion | Paper setting |
|---|:---:|:---:|:---:|---|
| `rtdetr-r18.yaml` | | | | baseline RT-DETR-R18 |
| `rtdetr-C2f-PartialSFS.yaml` | ✓ | | | ablation A |
| `rtdetr-ASE-Encoder.yaml` | | ✓ | | ablation B |
| `rtdetr-MS3D-Fusion.yaml` | | | ✓ | ablation C |
| `rtdetr-C2f-PartialSFS-ASE-Encoder.yaml` | ✓ | ✓ | | ablation A+B |
| `rtdetr-C2f-PartialSFS-MS3D-Fusion.yaml` | ✓ | | ✓ | ablation A+C |
| `rtdetr-ASE-Encoder-MS3D-Fusion.yaml` | | ✓ | ✓ | ablation B+C |
| **`rtdetr-AMSCF-Net.yaml`** | ✓ | ✓ | ✓ | **full model (AMSCF-Net)** |

The standard RT-DETR size variants (`rtdetr-r34.yaml`, `rtdetr-r50.yaml`,
`rtdetr-r101.yaml`, `rtdetr-l.yaml`, `rtdetr-x.yaml`) are kept as reference baselines.

A quick check of parameter counts:

```python
from ultralytics import RTDETR
m = RTDETR('ultralytics/cfg/models/rt-detr/rtdetr-AMSCF-Net.yaml')
n = sum(p.numel() for p in m.model.parameters())
print(f'{n / 1e6:.1f} M parameters')
```

---

## 3. Installation

Requirements: Python >= 3.8, PyTorch >= 1.8 (tested with Python 3.10, PyTorch 2.2.2,
CUDA 12.1), plus the packages listed in `requirements.txt`.

```bash
git clone https://github.com/wangzhi-analyze/AMSCF-Net.git
cd AMSCF-Net

# If this directory contains AMSCF-Net.zip instead of requirements.txt:
# unzip AMSCF-Net.zip
# cd AMSCF-Net

pip install -r requirements.txt
```

If you downloaded the repository as `AMSCF-Net.zip`, extract it first and run the commands
from the extracted `AMSCF-Net/` directory. The current directory should contain
`requirements.txt` and the `ultralytics/` folder.

Run the scripts **from the repository root** (the local `ultralytics` package is used
directly, no installation is required).

---

## 4. Dataset

The self-collected dataset contains six rice diseases under field conditions:
bacterial blight, leaf streak, rice blast, false smut, sheath blight and rice tungro
disease. The paper reports 4,064 original images, split at image level into
3,251 / 406 / 407 (train / val / test); the training set is offline-augmented to
19,506 images. Dataset statistics are summarized in Table 1 of the paper.

The GitHub repository contains a **60-image sample** for inspection:

```
data/datasets/
|-- train/     # 36 original rice images
|-- val/       # 12 original rice images
`-- test/      # 12 original rice images
```

The sample **does not include augmented images or YOLO labels**. It is provided to show
the image format and image-level/split convention; it is not sufficient to reproduce the
training, evaluation, or the 4,064-row split manifest. The complete 4,064-image labeled
dataset and the trained model weights are available from the corresponding author upon
reasonable request.

If you have the full labeled dataset, YOLO labels should be placed next to the images as
`<image name>.txt` (one line per object: `class x_center y_center width height`, normalised
to 0-1) or in a `labels/` folder. The class indices in `data/rice.yaml` are:

```
0 bacterial blight
1 leaf streak
2 rice blast
3 false smut
4 sheath blight
5 rice tungro disease
```

`data/rice.yaml` uses `path: datasets`, which is resolved relative to the YAML
file itself (i.e. `data/datasets`).

### Dataset split and manifest

The 4,064-row split manifest is provided at `splits/split_manifest.csv`. It contains
**one row per original image**, not per augmented image, with the final filename, original
filename (when available), class, split, image width/height, number of boxes, MD5 hash, and
perceptual hash. The `original_file` column can be filled with the raw or temporary filename
mapping; the generator leaves it empty if no mapping is supplied. The per-class summary is
provided at `splits/split_manifest_summary.csv`.

The manifest can be regenerated or validated with `generate_split_manifest.py`:

```bash
python generate_split_manifest.py \
  --root data/datasets \
  --out splits/split_manifest.csv \
  --summary splits/split_manifest_summary.csv \
  --report splits/split_manifest_report.txt
```

The script scans the training/validation/test images, ignores already-augmented files
(`*_aug*`), reads the YOLO labels, and checks the expected counts (4,064 originals,
3,251/406/407 split, and 5,645 original-level boxes). On the 60-image sample it will report
`CHECK`; on the complete labeled dataset it should report `PASS`.

The complete labeled dataset is required to generate the real 4,064-row manifest. The
18-row template is not the deliverable and should not be submitted as the final manifest.

### Offline augmentation

`augment.py` implements the offline augmentation described in the paper
(Section 2.2). For each original training image, five augmented variants are
generated (original + 5 = sixfold expansion), following the four steps:

1. Random optical transformations - brightness/contrast (±0.2), saturation
   [0.8, 1.2], hue ±10°, optional gamma correction [0.8, 1.2].
2. Random geometric transformations - rotation [-20°, 20°], scaling [0.8, 1.2],
   translation [-0.1, 0.1] of image width/height, occasional perspective warping
   [0.02, 0.08]. YOLO boxes are transformed together with the image if labels exist.
3. Noise injection - Gaussian noise (sigma in [5, 20], 0-255) or salt-and-pepper
   noise (density [0.001, 0.01]), optionally with a 3 x 3 Gaussian blur.
4. Constrained random erasing - area ratio [0.02, 0.10], aspect ratio [0.3, 3.3];
   a region is accepted only if its IoU with every lesion box is below 0.2 and at
   least 70% of each lesion box remains visible, otherwise it is resampled.

```bash
python augment.py --source data/datasets/train --variants 5
```

Augmented images are saved next to the originals as `<stem>_aug1.jpg` ...
`<stem>_aug5.jpg` (and `<stem>_aug1.txt` ... if labels exist). Only the training
split is augmented, and already-augmented files are skipped, so the script can be
re-run safely. The sample data do not include augmented images. The 19,506-image
augmented training set is generated by running this script on the full labeled training
set; augmenting the unlabeled 60-image sample is only for format testing and should not be
used for training.

---

## 5. Training

The commands below require the complete labeled dataset and trained weights. The 60-image
sample in this repository has no labels and is not sufficient for training or evaluation.

The paper uses: input size 640 x 640, batch size 8, SGD, initial learning rate 0.01,
momentum 0.937, weight decay 5e-4, 300 epochs. All of these are the defaults of `train.py`.

```bash
# Full AMSCF-Net
python train.py --model ultralytics/cfg/models/rt-detr/rtdetr-AMSCF-Net.yaml \
                --data data/rice.yaml --epochs 300 --batch 8 --imgsz 640

# Baseline RT-DETR-R18
python train.py --model ultralytics/cfg/models/rt-detr/rtdetr-r18.yaml \
                --data data/rice.yaml

# An ablation variant, e.g. ASE-Encoder only
python train.py --model ultralytics/cfg/models/rt-detr/rtdetr-ASE-Encoder.yaml \
                --data data/rice.yaml --name ase
```

Use `--device 0` (or `--device 0,1`) to select GPUs. The same configs can also be
used through the Ultralytics CLI, e.g.:

```bash
yolo detect train model=ultralytics/cfg/models/rt-detr/rtdetr-AMSCF-Net.yaml data=data/rice.yaml epochs=300 batch=8 imgsz=640
```

---

## 6. Evaluation, inference and export

```bash
# Validation on the test split (prints P, R, mAP@0.5, mAP@0.5:0.95, FPS, params, GFLOPs, size)
python val.py --model runs/train/amscf/weights/best.pt --data data/rice.yaml --split test

# Detection on images / a folder / a video
python detect.py --model runs/train/amscf/weights/best.pt --source data/datasets/test

# Export to ONNX
python export.py --model runs/train/amscf/weights/best.pt --format onnx
```

---

## 7. Results reported in the paper

### Comparison with other detectors (Table 2)

| Model | P (%) | R (%) | mAP@0.5 (%) | mAP@0.5:0.95 (%) | FPS | Params (M) | Size (MB) | FLOPs (G) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Faster R-CNN | 83.9 | 77.5 | 82.9 | 68.9 | 15.8 | 41.8 | 167.2 | 134.3 |
| SSD | 82.2 | 76.8 | 76.8 | 60.8 | 57.4 | 26.3 | 105.2 | 62.4 |
| TOOD | 83.1 | 80.7 | 85.2 | 69.6 | 33.2 | 32.6 | 130.4 | 199.6 |
| YOLOv5m | 81.9 | 79.6 | 88.3 | 71.5 | 100.5 | 25.1 | 100.4 | 49.0 |
| YOLOv8m | 85.2 | 82.4 | 88.6 | 73.7 | 114.8 | 25.9 | 103.6 | 78.9 |
| YOLOv9m | 81.2 | 78.6 | 88.5 | 73.1 | 95.1 | 20.1 | 80.4 | 76.8 |
| YOLOv11m | 83.2 | 80.6 | 89.6 | 74.1 | 110.2 | 20.1 | 80.4 | 68.0 |
| YOLOv13l | 87.4 | 79.1 | 88.5 | 73.2 | 94.2 | 27.6 | 110.4 | 88.4 |
| RT-DETR-R18 | 85.4 | 82.6 | 89.2 | 74.1 | 95.6 | 20.0 | 80.0 | 60.0 |
| **AMSCF-Net** | **90.7** | **86.5** | **93.5** | **75.3** | 77.2 | **17.8** | **71.2** | 63.4 |

![Detection performance comparison](figures/radar.png)

### Ablation study (Table 3)

A = C2f-PartialSFS, B = ASE-Encoder, C = MS3D-Fusion.

| Model | A | B | C | P (%) | R (%) | mAP@0.5 (%) | FPS | Params (M) | FLOPs (G) |
|---|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|
| Baseline | | | | 85.4 | 82.6 | 89.2 | 95.6 | 20.0 | 60.0 |
| A | ✓ | | | 85.0 | 82.3 | 89.0 | 91.9 | 18.1 | 58.0 |
| B | | ✓ | | 88.9 | 85.1 | 91.6 | 87.6 | 19.9 | 59.5 |
| C | | | ✓ | 88.4 | 84.6 | 91.0 | 86.4 | 19.8 | 59.9 |
| A+B | ✓ | ✓ | | 89.6 | 85.4 | 92.0 | 84.5 | 18.0 | 60.5 |
| A+C | ✓ | | ✓ | 89.0 | 85.0 | 91.4 | 83.3 | 17.9 | 60.9 |
| B+C | | ✓ | ✓ | 90.0 | 85.9 | 92.6 | 79.8 | 19.7 | 62.4 |
| A+B+C | ✓ | ✓ | ✓ | 90.7 | 86.5 | 93.5 | 77.2 | 17.8 | 63.4 |

![Ablation study](figures/ablation_3d.png)

All numbers are as reported in the paper (training / testing on the self-collected rice
disease dataset, input size 640 x 640). The results are from a single training run.

FPS values are model inference throughput measured on an NVIDIA RTX 3090 (PyTorch 2.2.2,
CUDA 12.1, FP32, batch size 1, 640 x 640; 10 warm-up iterations and 200 timed iterations).
Image preprocessing, postprocessing and NMS for models that use NMS are excluded;
RT-DETR-based models are NMS-free. The reported FPS is not end-to-end application latency
and does not include the PyQt5 interface. AMSCF-Net's 77.2 FPS is lower than the 95.6 FPS of
RT-DETR-R18; its advantage is in accuracy, parameter count and model size rather than
inference speed.

The paper also reports a cross-dataset evaluation on the public YOLO-RLD dataset using the
four shared disease classes, without target-domain fine-tuning (Section 3.4 and Table 4 of
the paper).

---

## 8. Repository structure

```
AMSCF-Net/
├── README.md
├── LICENSE
├── requirements.txt
├── data/
│   ├── rice.yaml                      # dataset configuration (six classes)
│   └── datasets/                      # 60-image sample (36 train / 12 val / 12 test)
├── splits/
│   ├── split_manifest.csv             # 4,064 rows, one per original image
│   └── split_manifest_summary.csv     # per-class image and box counts
├── train.py                           # training script
├── augment.py                         # offline augmentation (paper Section 2.2)
├── generate_split_manifest.py         # manifest generation/validation
├── val.py                             # validation + complexity/speed report
├── detect.py                          # inference script
├── export.py                          # ONNX export script
├── figures/                           # architecture and module figures
└── ultralytics/
    ├── cfg/
    │   ├── default.yaml
    │   ├── models/rt-detr/            # model configs (AMSCF-Net, ablations, baselines)
    │   └── trackers/
    ├── nn/
    │   ├── modules/                   # Ultralytics base modules (Conv, C2f, RepC3, AIFI, RTDETRDecoder, ...)
    │   ├── extra_modules/             # the three paper modules
    │   │   ├── partialsfs.py          # C2fPartialSFS, PartialSFS, SFSConv
    │   │   ├── ase_encoder.py         # ASEEncoder, ASSA, Mona, SEFN
    │   │   └── ms3d_fusion.py         # MS3DFusion, DySample, ZoomCat, Add
    │   └── tasks.py                   # model parser / builders
    ├── models/                        # RT-DETR and YOLO task implementations
    ├── engine/                        # trainer / validator / predictor / exporter
    ├── data/                          # dataset loaders and augmentations
    ├── trackers/
    └── utils/
```

---

## 9. Acknowledgements

This work builds on [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) and
[RT-DETR](https://github.com/lyuwenyu/RT-DETR). We gratefully acknowledge the authors of
the components used in the proposed modules: SFS-Conv, ASSA (Adaptive Sparse
Self-Attention), Mona (Multi-cognitive Visual Adapter), SEFN
(Spatially-Enhanced Feed-forward Network), DySample and ASF (ZoomCat).

---

## 10. License

This repository is released under the GNU Affero General Public License v3.0 (AGPL-3.0),
inherited from Ultralytics YOLOv8. See [LICENSE](LICENSE) for details.

---

## 11. Citation

```bibtex
@article{wang2025amscfnet,
  title   = {AMSCF-Net: Adaptive Multi-Scale Contextual Fusion Network for Rice Disease Detection},
  author  = {Wang, Zhi and Feng, Yihu and Feng, Zhen and Wu, Haixin},
  journal = {[to be updated]},
  year    = {2025}
}
```
