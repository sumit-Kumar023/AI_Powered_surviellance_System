# AI-Powered Video Surveillance System for Anomaly Detection

An end-to-end deep learning benchmark for automated **Spatiotemporal Video Anomaly Detection (VAD)** on real-world CCTV footage from the **UCF-Crime** dataset. This project implements, evaluates, and compares **three sequence-modeling paradigms**—Recurrent Neural Networks (`Bi-LSTM`), Vision Transformers (`Swin Transformer`), and Selective State Space Models (`Bidirectional Mamba`)—across multi-class anomaly classification (`Burglary`, `Explosion`, `Fighting`, `RoadAccidents`) and binary anomaly detection (`Normal` vs. `Anomaly`).

> **National Institute of Technology (NIT) Kurukshetra** · Candidate: Sumit Kumar (Roll No. 123108014)

---

## 🔗 Project Resources

* **GitHub Repository:** [sumit-Kumar023/AI_Powered_surviellance_System](https://github.com/sumit-Kumar023/AI_Powered_surviellance_System)
* **Kaggle Notebook:** [AI-Powered Surveillance System (Kaggle)](https://www.kaggle.com/code/sumitkumar013/ai-powered-surveillance-system/edit)
* **Dataset:** [UCF-Crime Dataset on Kaggle](https://www.kaggle.com/datasets/odins0n/ucf-crime-dataset)

---

## ⚡ At a Glance

* **Goal:** Automatically detect anomalous events (Burglary, Explosion, Fighting, RoadAccidents) in CCTV video.
* **Method:** Three deep-learning designs compared on the same benchmark, UCF-Crime.
* **Best overall:** Fire-Swin (**85.20%** 4-class accuracy, **90.90%** binary accuracy).
* **Most efficient:** Spatial-BiMamba (linear-time $\mathcal{O}(L)$, **85.73%** binary accuracy even on $64 \times 64$ frames).

---

## 📌 Problem Statement

Modern CCTV infrastructure produces huge volumes of continuous video across public spaces, highways, shops, and residential complexes. Manual monitoring does not scale: studies show that security staff watching nine screens at once can miss up to **60%** of critical events. Classical computer-vision pipelines built on handcrafted features (HOG, SIFT, optical flow) also degrade under changing lighting, camera angles, crowd density, and compression.

This repository addresses automated surveillance alerting through:

1. **Binary Anomaly Detection:** Distinguishing routine surveillance footage (`NormalVideos`) from anomalous events in real time with low false-alarm rates.
2. **Multi-Class Anomaly Classification:** Categorizing detected anomalies into specific high-priority crime types (`Burglary`, `Explosion`, `Fighting`, `RoadAccidents`).

---

## 🧠 Implemented Solutions & Methodologies

| Model ID | Paradigm | Architectural Pipeline | Reference Foundation |
| :--- | :--- | :--- | :--- |
| Solution 1 | CRBA | `DenseNet201` + Stacked `Bi-LSTM` + Residual Temporal Multi-Attention | Natha et al., *Sensors*, 2025 |
| Solution 2 | Fire-Swin | Time-Distributed CNN + SqueezeNet `Fire Module` + `Swin Transformer` | Alshalawi et al., *J. Eng. Res.*, 2026 |
| Solution 3 | Spatial-BiMamba | 6-channel (RGB + motion) `ResNet18` + Stacked `Bi-Mamba` (S6) + Attention Pooling | Based on Gu & Dao, arXiv:2312.00752, 2024 |

### Solution 1: CRBA (`DenseNet201` + Stacked `Bi-LSTM` + Temporal Multi-Attention)

* **Reference:** Natha et al., *"Deep BiLSTM Attention Model for Spatial and Temporal Anomaly Detection in Video Surveillance,"* **Sensors**, vol. 25, no. 1, p. 251, 2025.
* **Methodology:**
  * Samples **25 evenly spaced frames** ($224 \times 224 \times 3$) per video.
  * Extracts dense spatial features via ImageNet-pretrained **`DenseNet201`** (4 dense blocks): $X_l = H_l([X_0, \dots, X_{l-1}])$.
  * Models forward and backward temporal dependencies using stacked **`Bi-LSTM`** layers combined with **Residual Temporal Multi-Attention** (softmax temporal attention) to weight key anomalous frames.
  * Trained using **Categorical Focal Loss** ($\gamma = 2.0$) with `Adam` (lr $= 10^{-4}$) to handle class imbalance.
* **Pros:** Dense feature reuse preserves low-level cues (flames, smoke, weapons); attention weights isolate critical frames and suppress static background; Focal Loss mitigates class imbalance.
* **Cons:** Sequential $\mathcal{O}(L)$ recurrence limits GPU parallelism on long video streams; global pooling collapses each 2D feature grid into one vector, losing multi-object spatial interactions; heavy footprint (~20M+ parameters).

### Solution 2: Fire-Swin (`TDCNN` + SqueezeNet `Fire Module` + `Swin Transformer`)

* **Reference:** Alshalawi et al., *"Fire Swin: Video Anomaly Detection Using a Hybrid Model with Convolutional Layers, Fire Module, and Swin Transformer,"* **Journal of Engineering Research**, vol. 14, pp. 811–819, 2026.
* **Methodology:**
  * Samples **20-frame snippets** ($T = 20$; take 1 frame, skip 2) at $256 \times 256 \times 3$.
  * Extracts local spatial features with three **`TimeDistributed(Conv2D)`** layers (16, 32, 3 filters), followed by a **SqueezeNet `Fire Module`** ($S = 16$, $E_1 = 64$, $E_2 = 64$: $1 \times 1$ squeeze + parallel $1 \times 1$ and $3 \times 3$ expand) to compress feature channels.
  * Models global spatiotemporal interactions across 4 hierarchical **`Swin Transformer`** stages using Shifted-Window Multi-Head Self-Attention (`SW-MSA`, `window_size = 2`, `shift_size = 1`), trained with `RMSprop` (lr $= 0.001$).
* **Pros:** Highest accuracy—**85.20%** on 4 classes (+7.00 points over Solution 1) and **90.90%** binary; the `Fire Module` prevents parameter explosion before self-attention; shifted windows capture local cues and scene-wide motion at cost linear in image size.
* **Cons:** Quadratic $\mathcal{O}(L^2)$ temporal attention and KV-cache overhead keep clips short ($T = 20$); needs careful gradient normalization (`RMSprop` + weight decay) to avoid early instability; multi-stage window shifting is slower on low-power CCTV hardware.

### Solution 3: Spatial-BiMamba (6-Channel `ResNet18` + `Bidirectional Mamba S6`)

* **Reference:** Gu & Dao, *"Mamba: Linear-Time Sequence Modeling with Selective State Spaces,"* **arXiv:2312.00752**, 2024.
* **Methodology:**
  * Reconstructs $T = 16$ chronological frames ($64 \times 64$ upscaled to $96 \times 96$, stride 10) from the extracted UCF-Crime frame dataset.
  * Concatenates normalized RGB channels with frame-to-frame motion differences ($\vert I_t - I_{t-1} \vert$) into a **6-channel spatio-temporal tensor** of shape $(B, 16, 6, 96, 96)$.
  * **Spatial backbone:** modified 6-channel **`ResNet18`** (Conv1: $6 \rightarrow 64$, ImageNet pretrained) → Global Average Pooling ($512$-D) → `Linear(512 → 256)` + `LayerNorm` + `SiLU` + `Dropout`.
  * **Temporal model:** two stacked **Bidirectional Mamba (`Bi-Mamba` S6)** blocks ($d = 256$, $N = 16$, $E = 2$). Each applies `LayerNorm` + `Linear(256 → 1024)` split into $[X, Z]$, runs forward ($t = 1 \rightarrow T$) and backward ($t = T \rightarrow 1$) causal `Conv1D` ($k = 3$) + Selective SSM with input-dependent Zero-Order Hold (ZOH) discretization, then `SiLU` gating, `Linear(1024 → 256)` projection, and a residual connection:

    $$
    \Delta_t = \text{softplus}(\text{Linear}(x_t)), \quad \overline{A}_t = \exp(\Delta_t A), \quad \overline{B}_t = \Delta_t B_t \tag{1}
    $$

    $$
    h_t = \overline{A}_t h_{t-1} + \overline{B}_t x_t, \quad y_t = C_t h_t + D x_t \tag{2}
    $$

  * **Pooling & dual heads:** Attention-weighted temporal pooling $C = \sum_t \alpha_t h_t$ → `LayerNorm` + `Dropout(0.4)` → `Linear(256 → 5)` + `Softmax`, producing **Part A** (4-class anomaly classification) and **Part B** (binary detection at the optimal PR threshold $P_{anom} \ge 0.13$).
  * **Training:** `AdamW` with differential learning rates (3e-4 CNN / 1e-3 Mamba) + cosine schedule, label smoothing (0.1), and $\sqrt{N_c}$ class-balanced sampling. ~12.4M total parameters (~3.2M in the Mamba head).
* **Pros:** Linear $\mathcal{O}(L)$ complexity with constant per-step state for streaming CCTV (no quadratic attention matrices or KV caches); input-dependent $\Delta_t$, $B_t$, $C_t$ skip routine frames and lock onto abrupt changes (**85.73%** binary accuracy, **70.7%** recall on RoadAccidents); frame differences give an explicit motion cue without costly optical flow.
* **Cons:** Weak fine-grained accuracy (**29.33%** on the raw subset) because $64 \times 64$ frames sampled every 10th frame, with no bounding boxes, lose spatial detail and carry weak-label noise; 1D SSMs lack native 2D spatial bias without a high-resolution ($224 \times 224$+) encoder; peak speed needs compiled `causal-conv1d` / `mamba-ssm` CUDA kernels matched to the PyTorch/CUDA version.

---

## 📊 Consolidated Results Comparison

| Metric / Aspect | Solution 1: CRBA (`DenseNet201 + Bi-LSTM`) | Solution 2: Fire-Swin (`TDCNN + Fire + Swin`) | Solution 3: Spatial-BiMamba (`6-Ch ResNet18 + Bi-Mamba`) |
| :--- | :---: | :---: | :---: |
| **Temporal Mechanism** | `Bi-LSTM` + Temporal Attention | Hierarchical `Swin Transformer` | `Bidirectional Mamba (S6)` |
| **Sequence Complexity** | $\mathcal{O}(L)$ sequential | $\mathcal{O}(L^2)$ window attention | $\mathcal{O}(L)$ parallel associative scan |
| **Input Resolution** | $224 \times 224$ (25 frames) | $256 \times 256$ (20 frames) | $64 \times 64 \rightarrow 96 \times 96$ (16 frames, 6-Ch) |
| **Model Footprint** | High (~20M+ params) | Moderate (~4–8M params) | Lightweight (~12.4M total) |
| **4-Class Accuracy** | **78.20%** | **85.20%** | **79.08%** |
| **4-Class Precision** | **78.20%** | — | **73.76%** *(72.30% weighted)* |
| **4-Class Recall** | **76.90%** | — | **77.49%** |
| **4-Class F1-Score** | **76.50%** | **83.20%** | **77.94%** |
| **4-Class ROC-AUC** | — | **82.66%** | **77.25%** |
| **Binary Accuracy (`Normal` vs. `Anomaly`)** | — | **90.90%** | **85.73%** |
| **Binary Precision** | — | **91.95%** | **80.52%** |
| **Binary Recall** | — | **89.68%** | **88.38%** |
| **Binary F1-Score** | — | **89.80%** | **83.88%** |
| **Binary ROC-AUC** | — | **90.20%** | **85.33%** |

> Solution 3 clears **3,716 of 3,984** normal clips correctly (**93.3% specificity**) at threshold $0.13$.

### Solution 3 Per-Class Anomaly Breakdown (`1,098` Test Clips)

| Anomaly Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Burglary** | 0.389 | 0.252 | 0.306 | 472 |
| **Explosion** | 0.582 | 0.162 | 0.253 | 395 |
| **Fighting** | 0.097 | 0.378 | 0.154 | 74 |
| **RoadAccidents** | 0.283 | 0.707 | 0.404 | 157 |
| *Macro Average* | 0.338 | 0.375 | 0.279 | 1098 |
| *Weighted Average* | 0.423 | 0.293 | 0.291 | 1098 |

---

## 💡 Key Insights

* **Resolution vs. streaming efficiency:** Despite $64 \times 64$ inputs (upscaled to $96 \times 96$), Spatial-BiMamba reaches 85.73% binary accuracy with linear complexity and constant per-step memory, driven by motion differencing and differential learning rates. Fire-Swin wins on raw accuracy at the cost of $\mathcal{O}(L^2)$ attention and KV-cache overhead.
* **Spatial resolution & weak-label sensitivity:** High resolution ($224 \times 224$+) is critical for fine-grained subtype separation (e.g., Burglary vs. Fighting); $64 \times 64$ extracts introduce weak-label noise and spatial blur.

---

## 🚀 Quickstart & Usage (Kaggle / Local GPU)

### 1. Clone the Repository

```bash
git clone https://github.com/sumit-Kumar023/AI_Powered_surviellance_System.git
cd AI_Powered_surviellance_System
```

### 2. Install Dependencies

```bash
pip install torch torchvision numpy pandas scikit-learn matplotlib seaborn pillow tqdm
```

### 3. Run on Kaggle (Recommended: Tesla T4 GPU)

1. Open the [Kaggle Notebook](https://www.kaggle.com/code/sumitkumar013/ai-powered-surveillance-system/edit).
2. Attach the [UCF-Crime Dataset](https://www.kaggle.com/datasets/odins0n/ucf-crime-dataset) (`/kaggle/input/datasets/odins0n/ucf-crime-dataset`).
3. Enable **GPU T4** and **Internet** (for ImageNet `ResNet18` / `DenseNet201` pretrained weights) under *Session Options*.
4. Execute the notebook cells sequentially to cache clips into RAM, train the `ResNetBiMambaSurveillance` model, and generate evaluation metrics and confusion matrices.

---

## 🔮 Future Scope

* **Hybrid Transformer-Mamba Architectures (Jamba-Inspired):** Following *Jamba: A Hybrid Transformer-Mamba Language Model* (Lieber et al., AI21 Labs, `arXiv:2403.19887`), interleaving Mamba layers with attention layers overcomes pure Mamba's recall limits at scale while keeping throughput high. Pairing high-resolution spatial compression (`TDCNN + Fire Module` / `Swin` blocks) with linear-time `Bi-Mamba` layers targets Solution 3's multi-class recall bottleneck while preserving real-time efficiency.
* **High-Resolution Spatial Encoders & Bounding-Box Localization:** Scaling input frames to $224 \times 224+$ and integrating `YOLOv8` / `DeepSORT` object tracking to localize suspects in crowded scenes.
* **Edge Deployment:** Quantizing the linear-time `Bi-Mamba` model to `FP16` / `INT8` using `TensorRT` for real-time inference on NVIDIA Jetson edge cameras, moving toward a production-ready smart-city pipeline.

---

## 📚 References

1. **Natha, S., Ahmed, F., Siraj, M., Lagari, M., Altamimi, M., & Chandio, A. A.** (2025). *Deep BiLSTM Attention Model for Spatial and Temporal Anomaly Detection in Video Surveillance*. Sensors, 25(1), 251.
2. **Alshalawi, A., Abdul, W., & Muhammad, G.** (2026). *Fire Swin: Video Anomaly Detection Using a Hybrid Model with Convolutional Layers, Fire Module, and Swin Transformer*. Journal of Engineering Research, 14, 811–819.
3. **Gu, A., & Dao, T.** (2024). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. arXiv preprint arXiv:2312.00752.
4. **Lieber, O., Lenz, B., Bata, H., Cohen, G., Osin, J., Dalmedigos, I., ... & Shoham, Y.** (2024). *Jamba: A Hybrid Transformer-Mamba Language Model*. arXiv preprint arXiv:2403.19887.
5. **Sultani, W., Chen, C., & Shah, M.** (2018). *Real-World Anomaly Detection in Surveillance Videos*. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 6479–6488.
