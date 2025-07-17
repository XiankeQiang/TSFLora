# TSFLora: Token-Compressed Split Fine-Tuning of Large AI Models for Wireless Edge Networks

## Overview
This repository contains the implementation of TSFLora, a token-compressed split fine-tuning framework that enables scalable and efficient adaptation
of LAMs across edge devices.

## Quick Start

### Installation
```bash
pip install torch torchvision timm peft pandas numpy matplotlib
```

### Pre-trained Models
Download ViT pre-trained weights:

```bash
mkdir -p vit_models/cifar10
# Download vit_base_patch32_224.pth and place in vit_models/cifar10/
# You can download from: https://github.com/huggingface/pytorch-image-models/releases
```

### Run Experiments

#### FedAvg with LoRA
```bash
python 2-FedAvg-Lora.py \
    --dataset_name cifar10 \
    --model_name vit_base_patch32_224 \
    --num_clients 100 \
    --num_selected_clients 10 \
    --Rounds 20 \
    --local_epoch 3 \
    --lr 0.1 \
    --batch_size 64 \
    --alpha 0.5 \
    --lorarank 32
```


## Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `dataset_name` | Dataset (cifar10/cifar100/tinyimage) | cifar10 |
| `model_name` | ViT model | vit_base_patch32_224 |
| `num_clients` | Total clients | 100 |
| `num_selected_clients` | Clients per round | 10 |
| `Rounds` | FL rounds | 50 |
| `local_epoch` | Local epochs | 5 |
| `alpha` | Non-IID degree | 0.5 |
| `lorarank` | LoRA rank | 32 |
| `cut_layer` | Split layer | 2 |
| `bit_width` | Quantization bits | 8 |

## Results
Results are saved in `result/` directory as CSV files.

---
*Review version - Complete code will be available upon acceptance.* 