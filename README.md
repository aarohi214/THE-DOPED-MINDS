# THE DOPED MINDS — Edge AI Defect Classification ✦

> A computer-vision prototype for recognizing semiconductor wafer and die defects with a lightweight CNN and an inference pipeline designed for edge deployment.

**Python · PyTorch · TorchVision · OpenCV · ONNX**

## Problem and approach

Visual defects can be difficult to classify consistently at scale. This project explores compact image classification and batch inference, with performance measurements that help evaluate suitability for edge devices. It contains training scripts for wafer-map imagery and an eight-class SEM workflow.

```mermaid
flowchart LR
  A["Labeled image folders"] --> B["Resize to 96 × 96; normalize"]
  B --> C["Compact CNN"]
  C --> D["Predicted class + confidence"]
  D --> E["Batch analysis / latency"]
  C --> F["PyTorch checkpoint"]
  F --> G["ONNX export"]
```

## Implementation highlights

- Four convolutional stages with batch normalization and pooling, followed by a dense classifier.
- Folder-based dataset loading, train/validation splitting, CPU/CUDA selection and checkpoint saving.
- Eight-class SEM model export to ONNX, including dynamic batch dimension and an optional ONNX checker.
- Simulated image-stream processing with batched predictions, confidence scores, throughput and mean latency.
- Separate warmed-up CPU inference microbenchmark using a real image when available or a synthetic tensor otherwise.

## Project map

| File | Purpose |
|---|---|
| `data_loader.py` | Dataset loading, transforms and train/validation split |
| `model.py` | Compact CNN architecture |
| `train.py`, `train_sem.py` | Train wafer-map and SEM classifiers |
| `detector.py`, `analysis.py`, `main.py` | Batch inference and summary statistics |
| `export_onnx.py`, `export_onnx_sem.py` | Export model checkpoints to ONNX |
| `inference_speed_test.py` | Warm-up and repeated forward-pass timing |
| `best_sem_model.pth`, `model_sem.onnx` | Included SEM checkpoint and exported model (keep ONNX external data alongside it) |

## Reproduce the demo

Use Python 3.10+ in a clean environment. The dataset archive is included, but extract it only if you have the appropriate data permissions. Training expects one folder per class.

```bash
git clone https://github.com/aarohi214/THE-DOPED-MINDS.git
cd THE-DOPED-MINDS
python -m venv .venv
# Activate .venv for your operating system
pip install -r requirements.txt pillow onnx
python inference_speed_test.py
```

The CPU benchmark uses the included SEM checkpoint. For the streaming demo or retraining, first update the hard-coded dataset path in the corresponding script to your extracted dataset directory, then run:

```bash
python main.py --count 100
python train_sem.py --epochs 5 --batch_size 32
python export_onnx_sem.py
```

Add `--cuda` to the main demo if your environment has a compatible CUDA installation. For downloading the wafer-map data, the optional download script uses `kagglehub`.

## Evaluation and next steps

The benchmark deliberately reports its device, average latency and throughput. Record dataset version, hardware, input size, batch size, warm-up, run count and accuracy when comparing results. This repository does not establish independently verified edge hardware performance.

- Replace machine-specific dataset paths with command-line arguments.
- Separate training and validation dataset transforms; the current random-split implementation shares a dataset object.
- Validate the checkpoint and class order, including clean-class handling, before relying on detection output.
- Compare PyTorch and ONNX predictions and measure p50/p95 latency on the intended edge device.

**Team project** · This repository is a prototype for experimentation, not a certified manufacturing inspection system.
