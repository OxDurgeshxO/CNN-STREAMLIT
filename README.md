# 👗 Fashion MNIST Image Classifier (CNN + Streamlit)

[![CNN Model CI](https://github.com/OxDurgeshxO/CNN-STREAMLIT/actions/workflows/ci.yml/badge.svg)](https://github.com/OxDurgeshxO/CNN-STREAMLIT/actions)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)


[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://cnn-fashion-classifier.durgeshdsinha.workers.dev/)
[![Python Version](https://img.shields.io/badge/python-3.9%20%7C%203.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg)](https://github.com/OxDurgeshxO/CNN-STREAMLIT)
[![Test Accuracy](https://img.shields.io/badge/test%20accuracy-89.3%25-brightgreen.svg)](https://github.com/OxDurgeshxO/CNN-STREAMLIT)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An end-to-end Deep Learning and Computer Vision web application built with **Streamlit**, **NumPy**, and **Plotly**. The application classifies Fashion-MNIST style images into 10 clothing categories.

> **Photo upload is experimental.** The model was trained only on Fashion-MNIST: small, centred, upright items on a black background. It often misreads real photos, sometimes with high confidence.

🌐 **Live Streamlit App:** [https://cnn-fashion-classifier.durgeshdsinha.workers.dev/](https://cnn-fashion-classifier.durgeshdsinha.workers.dev/)

---

## 🌟 Highlights & Features

- **⚡ Zero-Dependency High-Speed Inference**: Powered by a custom vectorized NumPy CNN forward pass (`np.lib.stride_tricks.as_strided` and `np.tensordot`), executing full deep inference in **< 5ms** with zero heavy framework bloat.
- **🌐 Universal Python Compatibility**: Completely immune to Python 3.14+ C-extension wheel deprecations — installs in seconds, and the same app runs fully in the browser via stlite (Pyodide) on Cloudflare Workers.
- **🎨 Interactive Streamlit UI**: Real-time image upload, sample gallery with instant 1-click testing, dynamic Plotly horizontal probability bar charts, and tensor inspection expanders.
- **🖼️ Smart Preprocessing Pipeline**:
  - Automatic RGBA white-canvas compositing for transparent PNGs.
  - Bicubic/Lanczos spatial downsampling to 28×28 grayscale.
  - Background check on the four image corners, which inverts images with a light background so they match the dark background the model was trained on.
- **📦 Pre-bundled Weights & Samples**: Pre-trained weights (`model_weights.npz`) and 7 sample images (taken from the Fashion-MNIST training set) are committed directly to the repository — **no prerequisite training needed to run immediately**.

---

## 🏷️ Supported Categories (Fashion MNIST)

| Index | Category | Emoji | Test images recognised |
|:---:|:---|:---:|:---:|
| 0 | T-shirt/top | 👕 | 82.1% |
| 1 | Trouser | 👖 | 96.4% |
| 2 | Pullover | 🧶 | 88.2% |
| 3 | Dress | 👗 | 92.9% |
| 4 | Coat | 🧥 | 83.4% |
| 5 | Sandal | 👡 | 94.1% |
| 6 | Shirt | 👔 | 65.5% |
| 7 | Sneaker | 👟 | 98.6% |
| 8 | Bag | 👜 | 97.9% |
| 9 | Ankle boot | 👢 | 93.8% |

Measured on all 10,000 Fashion-MNIST test images (89.3% overall). Shirts are the weakest class. These figures do not apply to real photos.

---

## 🧠 Neural Network Architecture

The model was trained on 60,000 Fashion MNIST examples and evaluated against 10,000 unseen test images:

```mermaid
graph LR
    Input["Input: 28×28×1"] --> Conv1["Conv2D: 32 filters (3×3, ReLU)"]
    Conv1 --> Pool1["MaxPool2D: 2×2"]
    Pool1 --> Conv2["Conv2D: 64 filters (3×3, ReLU)"]
    Conv2 --> Pool2["MaxPool2D: 2×2"]
    Pool2 --> Flat["Flatten: 1600 units"]
    Flat --> Dense1["Dense: 64 units (ReLU)"]
    Dense1 --> Dense2["Dense Output: 10 units (Softmax)"]
```

| Layer | Operation | Output Shape | Parameters |
|:---|:---|:---|:---|
| **Input** | Grayscale Tensor | `(28, 28, 1)` | 0 |
| **Conv2D_1** | 32 filters, 3×3 kernel, valid pad, ReLU | `(26, 26, 32)` | 320 |
| **MaxPool_1** | 2×2 max pooling, stride 2 | `(13, 13, 32)` | 0 |
| **Conv2D_2** | 64 filters, 3×3 kernel, valid pad, ReLU | `(11, 11, 64)` | 18,496 |
| **MaxPool_2** | 2×2 max pooling, stride 2 | `(5, 5, 64)` | 0 |
| **Flatten** | 5 × 5 × 64 | `(1600,)` | 0 |
| **Dense_1** | Fully connected, ReLU | `(64,)` | 102,464 |
| **Dense_2** | Classification layer, Softmax | `(10,)` | 650 |
| **Total** | — | — | **121,930 Parameters** (~489 KB) |

---

## 🚀 Quickstart & Local Setup

### 1. Clone the Repository
```bash
git clone https://github.com/OxDurgeshxO/CNN-STREAMLIT.git
cd CNN-STREAMLIT
```

### 2. Install Lightweight Dependencies
```bash
pip install -r requirements.txt
```
*(Dependencies: `streamlit`, `numpy`, `pillow`, `plotly`)*

### 3. Launch the App
```bash
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 🔬 Standalone Training (Optional)

If you wish to train the model from scratch using TensorFlow/Keras:

```bash
python train_model.py
```
This script downloads Fashion MNIST via `tf.keras.datasets`, executes training with data augmentation and early stopping, exports `model_weights.npz`, and outputs validation metrics.

---

## 📂 Repository Structure

```text
CNN-STREAMLIT/
├── .streamlit/
│   └── config.toml               # Streamlit styling & theme overrides
├── sample_images/                # Samples from the Fashion-MNIST training set
│   ├── Ankle_boot.png
│   ├── Bag.png
│   ├── Coat.png
│   ├── Dress.png
│   ├── Pullover.png
│   ├── T-shirt.png
│   └── Trouser.png
├── app.py                        # Main Streamlit application & vectorized inference
├── model_weights.npz             # Bundled pre-trained model weights (489 KB)
├── train_model.py                # Standalone model training & weights export script
├── requirements.txt              # Production dependency manifest
├── LICENSE                       # MIT License
└── README.md                     # Documentation & live demo links
```

---

## 👨‍💻 Author

**Durgesh Dutt Sinha**  
- **GitHub:** [@OxDurgeshxO](https://github.com/OxDurgeshxO)  
- **Live App (runs in your browser via stlite):** [cnn-fashion-classifier.durgeshdsinha.workers.dev](https://cnn-fashion-classifier.durgeshdsinha.workers.dev/)
