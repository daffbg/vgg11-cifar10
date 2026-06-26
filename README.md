# VGG11 on CIFAR-10 (PyTorch)

> A PyTorch implementation of VGG11 trained on CIFAR-10 with learning rate sensitivity analysis.

---

## 📌 Overview

This project implements **VGG11** — from the VGGNet family introduced by Simonyan & Zisserman (2014) — using PyTorch (`torchvision.models.vgg11`, trained from random initialization — no pretrained weights). The model is trained on the **CIFAR-10** dataset and evaluated across multiple learning rates to study convergence behavior.

---

## 🏗️ Architecture

VGG11 uses a very deep architecture with **small 3×3 convolution filters** stacked uniformly. The final classifier is adapted for **10 classes** (CIFAR-10).

| Block | Layers | Channels |
|-------|--------|----------|
| Block 1 | Conv + ReLU + MaxPool | 64 |
| Block 2 | Conv + ReLU + MaxPool | 128 |
| Block 3 | 2× Conv + ReLU + MaxPool | 256 |
| Block 4 | 2× Conv + ReLU + MaxPool | 512 |
| Block 5 | 2× Conv + ReLU + MaxPool | 512 |
| Classifier | 3× FC (4096 → 4096 → 10) | — |

---

## 📂 Dataset

- **Dataset:** CIFAR-10 (auto-downloaded via `torchvision`)
- **Training samples:** 50,000
- **Test samples:** 10,000
- **Classes:** airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck
- **Input size:** Resized to 224×224

---

## ⚙️ Training Setup

| Parameter | Value |
|-----------|-------|
| Optimizer | SGD with Momentum (0.9) |
| Loss | CrossEntropyLoss |
| Epochs | 10 per run |
| Batch Size | 64 |
| Learning Rates Tested | 0.01, 0.001, 0.1 |

---

## 📊 Experiment: Learning Rate Sensitivity

Three training runs were conducted with different learning rates:

| Run | Learning Rate | Result |
|-----|--------------|--------|
| Run 1 | `0.01` | Stable and smooth convergence (Loss: 1.81 → ~0.3) |
| Run 2 | `0.001` | Loss continued improving, fine-tuning the same model further (Loss: 0.033 → 0.005) |
| Run 3 | `0.1` | Training diverged — Loss became `NaN` |

### 🔍 Key Finding
> A learning rate of **0.1** is too high for VGG11 on CIFAR-10 with SGD — it causes gradient explosion and `NaN` loss. The model showed best results training first at `lr=0.01` and then continuing at `lr=0.001`, rather than starting directly at the lower rate.

---

## 🚀 How to Run

### 1. Clone the repository
```bash
git clone https://github.com/daffbg/vgg11-cifar10.git
cd vgg11-cifar10
```

### 2. Install dependencies
```bash
pip install torch torchvision matplotlib
```

### 3. Run the notebook
```bash
jupyter notebook vgg11_cifar10.ipynb
```

> GPU is strongly recommended for VGG11 due to its depth.

---

## 🛠️ Requirements

```
torch
torchvision
matplotlib
jupyter
```

---

## 📖 Reference

> Simonyan, K., & Zisserman, A. (2014). *Very Deep Convolutional Networks for Large-Scale Image Recognition.* ICLR 2015.

---

## 👤 Author

**Sudipta Mondal**
GitHub: [github.com/daffbg](https://github.com/daffbg)
LinkedIn: [linkedin.com/in/sudipta-mondal-4553512a2](https://linkedin.com/in/sudipta-mondal-4553512a2)
