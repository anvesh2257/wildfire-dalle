# 🔥 Wildfire Classifier - DALL-E Inspired Vision Transformer

A **from-scratch** implementation of a DALL-E-inspired Vision Transformer for wildfire detection in images. Built with PyTorch, this project demonstrates how patch-based transformers can be used for image classification.

![Model Accuracy](https://img.shields.io/badge/Accuracy-79.72%25-green)
![Python](https://img.shields.io/badge/Python-3.8+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)

## 🎯 Features

- **Custom DALL-E Architecture**: Built from scratch, no pretrained weights
- **Patch-based Processing**: Images split into 16×16 patches (like DALL-E/ViT)
- **Multi-Head Self-Attention**: 6-head attention mechanism
- **Web Interface**: Upload images and get instant predictions
- **GPU Accelerated**: CUDA support for fast inference

## 🏗️ Architecture

```
Image (224×224×3)
       ↓
Patch Embedding (16×16 patches → 196 tokens)
       ↓
[CLS] Token + Positional Embeddings
       ↓
6× Transformer Blocks:
   ├── Layer Norm
   ├── Multi-Head Self-Attention (6 heads)
   ├── Residual Connection
   ├── Layer Norm
   ├── MLP (GELU activation)
   └── Residual Connection
       ↓
Layer Norm → Classification Head → 2 classes
```

### Model Specifications

| Parameter | Value |
|-----------|-------|
| Parameters | ~11M |
| Embedding Dim | 384 |
| Attention Heads | 6 |
| Transformer Layers | 6 |
| Patch Size | 16×16 |
| Input Size | 224×224 |

## 📊 Results

- **Training Accuracy**: 90.30%
- **Validation Accuracy**: 80.85%
- **Test Accuracy**: 79.72%

## 🚀 Quick Start

### Prerequisites

```bash
pip install torch torchvision flask pillow
```

### Run the Web App

```bash
python website.py
```

Open **http://localhost:5000** in your browser and upload an image!

### Command Line Prediction

```bash
python predict.py path/to/your/image.jpg
```

## 📁 Project Structure

```
wildfire-dalle/
├── website.py           # Flask web application
├── predict.py           # CLI prediction script
├── train_new.py         # Training script
├── best_fire_model.pth  # Trained model weights (download separately)
└── README.md
```

## 📥 Model Download

The trained model file (`best_fire_model.pth`, ~44MB) is too large for GitHub.

**Download from Google Drive**: [Coming Soon]

Or train your own model using the instructions below.

## 🔧 Training

To retrain the model on your own data:

1. Organize your images:
   ```
   data_new/
   ├── train/
   │   ├── fire/      # Fire images
   │   └── nofire/    # Non-fire images
   ├── valid/
   └── test/
   ```

2. Run training:
   ```bash
   python train_new.py
   ```

3. Model will be saved as `best_fire_model.pth`

## 🖥️ Web Interface

The web app features:
- 📷 Drag & drop image upload
- 🔥 Real-time predictions
- 📊 Confidence scores
- 🎨 Modern dark UI

## 📝 How It Works

1. **Patch Embedding**: The input image (224×224) is divided into 196 patches of 16×16 pixels each. Each patch is linearly projected to a 384-dimensional embedding.

2. **Positional Encoding**: Learnable positional embeddings are added to preserve spatial information.

3. **Transformer Blocks**: The sequence of patch embeddings passes through 6 transformer blocks with multi-head self-attention.

4. **Classification**: The [CLS] token's final representation is used for binary classification (fire/no fire).

## 🙏 Acknowledgments

- Architecture inspired by OpenAI's DALL-E and Google's Vision Transformer (ViT)
- Built with PyTorch

## 📄 License

MIT License
