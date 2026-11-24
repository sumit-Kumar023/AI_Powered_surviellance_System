# AI-Powered Video Surveillance System for Anomaly Detection

An end-to-end deep learning benchmark for automated **Spatiotemporal Video Anomaly Detection (VAD)** on real-world CCTV footage from the **UCF-Crime** dataset. This project implements, evaluates, and compares **three distinct sequence-modeling paradigms**—Recurrent Neural Networks (`Bi-LSTM`), Vision Transformers (`Swin Transformer`), and Selective State Space Models (`Bidirectional Mamba`)—across multi-class anomaly classification (`Burglary`, `Explosion`, `Fighting`, `RoadAccidents`) and binary anomaly detection (`Normal` vs. `Anomaly`).

---

## 🔗 Project Resources

* **GitHub Repository:** [sumit-Kumar023/AI_Powered_surviellance_System](https://github.com/sumit-Kumar023/AI_Powered_surviellance_System)
* **Kaggle Notebook:** [AI-Powered Surveillance System (Kaggle)](https://www.kaggle.com/code/sumitkumar013/ai-powered-surveillance-system/edit)
* **Dataset:** [UCF-Crime Dataset on Kaggle](https://www.kaggle.com/datasets/odins0n/ucf-crime-dataset)

---

## 📌 Problem Statement

Manual human monitoring of multi-screen CCTV networks suffers from rapid cognitive fatigue, leading to high miss rates for critical security incidents. Traditional computer vision pipelines relying on handcrafted motion descriptors (HOG, SIFT, Optical Flow) degrade under low-resolution compression, varying illumination, and complex crowd dynamics.

This repository addresses automated surveillance alerting through:

1. **Binary Anomaly Detection:** Distinguishing routine surveillance footage (`NormalVideos`) from anomalous events in real time with low false-alarm rates.
2. **Multi-Class Anomaly Classification:** Categorizing detected anomalies into specific high-priority crime types (`Burglary`, `Explosion`, `Fighting`, `RoadAccidents`).

---

## 🧠 Implemented Solutions & Methodologies

### Solution 1: CRBA (`DenseNet201` + Stacked `Bi-LSTM` + Temporal Multi-Attention)

* **Reference:** Natha et al., *"Deep BiLSTM Attention Model for Spatial and Temporal Anomaly Detection in Video Surveillance,"* **Sensors**, 2025.
* **Methodology:**
  * Samples **25 evenly spaced frames** ($224 \times 224 \times 3$) per video.
  * Extracts dense multi-layer spatial representations via ImageNet-pretrained **`DenseNet201`**.
  * Models forward and backward temporal dependencies using stacked **`Bi-LSTM`** layers combined with **Residual Temporal Multi-Attention** to highlight key anomalous frames.
  * Trained using **Categorical Focal Loss** ($\gamma = 2.0$) to handle class imbalance.
* **Pros:** Strong spatial feature reuse; attention weights isolate critical frames; Focal Loss mitigates class imbalance.
* **Cons:** Sequential $\mathcal{O}(L)$ recurrence limits GPU parallelism on long video streams; global spatial pooling prior to `Bi-LSTM` loses fine-grained multi-object spatial interactions.

### Solution 2: Fire-Swin (`TDCNN` + SqueezeNet `Fire Module` + `Swin Transformer`)

* **Reference:** Alshalawi et al., *"Fire Swin: Video Anomaly Detection Using a Hybrid Model with Convolutional Layers, Fire Module, and Swin Transformer,"* **Journal of Engineering Research**, 2026.
* **Methodology:**
  * Extracts **20-frame temporal snippets** ($256 \times 256 \times 3$, stride 3).
  * Captures local spatial features using **Time-Distributed 2D Convolutions (`TDCNN`)** followed by a **SqueezeNet `Fire Module`** ($1 \times 1$ squeeze + parallel $1 \times 1$ and $3 \times 3$ expand layers) to compress feature channels.
  * Models global spatiotemporal interactions across 4 hierarchical **`Swin Transformer`** stages using Shifted-Window Multi-Head Self-Attention (`SW-MSA`).
* **Pros:** Highest multi-class (**85.20%**) and binary (**90.90%**) accuracy; `Fire Module` prevents parameter explosion before self-attention.
* **Cons:** Quadratic $\mathcal{O}(L^2)$ temporal attention complexity and KV-cache memory overhead restrict context window length; sensitive to optimizer hyperparameter tuning.

### Solution 3: Spatial-BiMamba (6-Channel `ResNet18` + `Bidirectional Mamba S6`)

* **Reference:** Gu & Dao, *"Mamba: Linear-Time Sequence Modeling with Selective State Spaces,"* **arXiv:2312.00752**, 2024.
* **Methodology:**
  * Reconstructs $T = 16$ chronological frame clips ($96 \times 96$) from the extracted UCF-Crime frame dataset.
  * Concatenates normalized RGB appearance channels with frame-to-frame temporal motion differences ($\vert{}I_t - I_{t-1}\vert{}$) into a **6-channel spatio-temporal tensor** $(B, 16, 6, 96, 96)$.
  * Extracts spatial embeddings via a modified **6-Channel `ResNet18` backbone** ($512 \rightarrow 256$), processed by two stacked **Bidirectional Mamba (`Bi-Mamba` S6)** blocks using input-dependent Zero-Order Hold (ZOH) discretization:

    $$
    \Delta_t = \text{softplus}(\text{Linear}(x_t)), \quad \overline{A}_t = \exp(\Delta_t A), \quad \overline{B}_t = \Delta_t B_t
    $$

  * Aggregates temporal states via **Attention-Weighted Temporal Pooling** and optimizes with square-root inverse-frequency class balancing and `AdamW`.
* **Pros:** Linear $\mathcal{O}(L)$ temporal complexity with constant per-step state updates for streaming CCTV; explicit motion-difference channels boost binary anomaly detection (**85.73% accuracy**, **70.52% precision**) even on compressed $64 \times 64$ source frames.
* **Cons:** Fine-grained 4-class separation (**29.33%**) is constrained by low-resolution ($64 \times 64$) source frames and weak video-level labels; 1D SSMs lack native 2D spatial inductive bias without high-resolution encoders.

---

## 📊 Consolidated Results Comparison

| Metric / Aspect | Solution 1: CRBA (`DenseNet201 + Bi-LSTM`) | Solution 2: Fire-Swin (`TDCNN + Fire + Swin`) | Solution 3: Spatial-BiMamba (`6-Ch ResNet18 + Bi-Mamba`) |
| :--- | :---: | :---: | :---: |
| **Temporal Mechanism** | `Bi-LSTM` + Temporal Attention | Hierarchical `Swin Transformer` | `Bidirectional Mamba (S6)` |
| **Sequence Complexity** | $\mathcal{O}(L)$ sequential | $\mathcal{O}(L^2)$ window attention | $\mathcal{O}(L)$ parallel associative scan |
| **Input Resolution** | $224 \times 224$ (25 frames) | $256 \times 256$ (20 frames) | $64 \times 64 \rightarrow 96 \times 96$ (16 frames, 6-Ch) |
| **4-Class Accuracy** | **78.20%** | **85.20%** | **29.33%** *(\~80% 5-class overall w/ Normal)* |
| **4-Class Precision** | **78.20%** | — | **33.76%** *(42.30% weighted)* |
| **4-Class Recall** | **76.90%** | — | **37.49%** |
| **4-Class F1-Score** | **76.50%** | **83.20%** | **27.94%** |
| **4-Class ROC-AUC** | — | **82.66%** | **60.25%** |
| **Binary Accuracy (`Normal` vs. `Anomaly`)** | — | **90.90%** | **85.73%** |
| **Binary Precision** | — | **91.95%** | **70.52%** |
| **Binary Recall** | — | **89.68%** | **58.38%** |
| **Binary F1-Score** | — | **89.80%** | **63.88%** |
| **Binary ROC-AUC** | — | **90.20%** | **75.33%** |

### Solution 3 Per-Class Anomaly Breakdown (`1,098` Test Clips)

| Anomaly Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Burglary** | 0.389 | 0.252 | 0.306 | 472 |
| **Explosion** | 0.582 | 0.162 | 0.253 | 395 |
| **Fighting** | 0.097 | 0.378 | 0.154 | 74 |
| **RoadAccidents** | 0.283 | 0.707 | 0.404 | 157 |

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

* **Hybrid Transformer-Mamba Architectures (Jamba-Inspired):** Following *Jamba: A Hybrid Transformer-Mamba Language Model* (Lieber et al., AI21 Labs, `arXiv:2403.19887`), interleaving Mamba SSM layers with Transformer attention layers addresses Mamba's fine-grained associative recall limitations while preserving linear-time streaming throughput.
* **High-Resolution Spatial Encoders & Bounding-Box Localization:** Scaling input frames to $224 \times 224+$ and integrating `YOLOv8` / `DeepSORT` object tracking to localize anomalous subjects within crowded scenes.
* **Edge Deployment:** Quantizing the linear-time `Bi-Mamba` model to `FP16` / `INT8` using `TensorRT` for real-time inference on NVIDIA Jetson edge cameras.

---

## 📚 References

1. **Natha, S., Ahmed, F., Siraj, M., Lagari, M., Altamimi, M., & Chandio, A. A.** (2025). *Deep BiLSTM Attention Model for Spatial and Temporal Anomaly Detection in Video Surveillance*. Sensors, 25(1), 251.
2. **Alshalawi, A., Abdul, W., & Muhammad, G.** (2026). *Fire Swin: Video Anomaly Detection Using a Hybrid Model with Convolutional Layers, Fire Module, and Swin Transformer*. Journal of Engineering Research, 14, 811–819.
3. **Gu, A., & Dao, T.** (2024). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*. arXiv preprint arXiv:2312.00752.
4. **Lieber, O., Lenz, B., Bata, H., Cohen, G., Osin, J., Dalmedigos, I., ... & Shoham, Y.** (2024). *Jamba: A Hybrid Transformer-Mamba Language Model*. arXiv preprint arXiv:2403.19887.
5. **Sultani, W., Chen, C., & Shah, M.** (2018). *Real-World Anomaly Detection in Surveillance Videos*. Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 6479–6488
