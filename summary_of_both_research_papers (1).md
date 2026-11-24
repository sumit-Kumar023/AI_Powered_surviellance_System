# Comprehensive Summary of Both Video Anomaly Detection Research Papers

This document provides a structured breakdown of the two research papers implemented and compared in this project:

1. **Paper 1 (BiLSTM-Attention):** *Deep BiLSTM Attention Model for Spatial and Temporal Anomaly Detection in Video Surveillance* (Natha et al., *Sensors*, 2025)
2. **Paper 2 (Fire-Swin Transformer):** *Fire Swin: Video Anomaly Detection Using a Hybrid Model with Convolutional Layers, Fire Module, and Swin Transformer* (Alshalawi et al., *Journal of Engineering Research*, 2026)

## 1. Paper 1: Deep BiLSTM Attention Model (CRBA)

**Citation:** Sarfaraz Natha, Fareed Ahmed, Mohammad Siraj, Mehwish Lagari, Majid Altamimi, and Asghar Ali Chandio, *"Deep BiLSTM Attention Model for Spatial and Temporal Anomaly Detection in Video Surveillance,"* **Sensors**, vol. 25, no. 1, p. 251, 2025.

### 1.1 Problem Statement

* **Limitations of Manual CCTV Monitoring:** Rapidly expanding CCTV networks generate overwhelming video streams. Manual monitoring suffers from high labor costs, human fatigue, lowered concentration, and missed critical events.
* **Spatiotemporal Modeling Gap:** Standard Convolutional Neural Networks (CNNs) excel at capturing spatial features within individual frames but fail to capture sequential temporal relationships across frames. Conversely, traditional Recurrent Neural Networks (RNNs) suffer from vanishing gradients and treat all time steps equally without focusing on the most critical frames.
* **Lack of Region-Specific Datasets:** Existing surveillance datasets lack dedicated, publicly available road-anomaly footage from South Asian traffic environments with diverse lighting, camera angles, and occlusions.

### 1.2 Proposed Solution

* **Composite Recurrent Bi-Attention (CRBA) Framework:** An end-to-end supervised deep learning pipeline that unifies transfer-learning spatial feature extraction (`DenseNet201`), bidirectional temporal sequence modeling (`Bi-LSTM`), and residual multi-attention layers to highlight critical anomalous frames and suppress background noise.
* **New Benchmark Dataset (RAD):** Compiled and released the **Road Anomaly Dataset (RAD)**, the first publicly available road anomaly dataset from South Asia.

### 1.3 Model Architecture

1. **Input & Frame Sampling:** Extracts **25 evenly spaced frames** across each video, resized to $224 \times 224 \times 3$, normalized to $[0, 1]$, and augmented via horizontal flipping, zooming, and rotation.
2. **Spatial Feature Extractor (`DenseNet201`):** Uses a pre-trained ImageNet `DenseNet201` backbone consisting of four dense blocks separated by $1 \times 1$ convolution and $2 \times 2$ max-pooling transition layers. Dense feature reuse ($X_l = H_l([X_0, X_1, \dots, X_{l-1}])$) improves gradient flow and spatial representation, followed by pooling to produce frame-level feature vectors.
3. **Temporal Modeling (`Stacked Bi-LSTM`):** Processes frame sequences in both forward ($h_t$) and backward ($h'_t$) directions simultaneously to capture past and future motion context.
4. **Multi-Attention Mechanism:** Stacked residual attention blocks compute frame relevance scores $r_t = \tanh(W H_t + b)$ and softmax attention weights $A_t = \frac{\exp(w_t r_t)}{\sum \exp(w_k r_k)}$ to weight informative time steps before passing representations to a `GlobalMaxPooling`, `Dense`, and `Softmax` classification head.
5. **Training Configuration:** `Adam` optimizer ($\text{lr} = 10^{-4}$), `GlorotUniform` initialization, **Categorical Focal Loss** (to mitigate class imbalance), batch size $32$, and $50$ epochs with early stopping.

### 1.4 Datasets Used

* **Road Anomaly Dataset (RAD):** Custom dataset compiled from mobile and CCTV cameras in Pakistan and international partners. Covers **4 real-world road anomaly classes**: *Snatching at Gunpoint (28%), Car Fire (26%), Fighting (26%),* and *Road Accident (20%)* across varied resolutions and day/night lighting conditions.
* **UCF-Crime Dataset (4 Major Categories):** Evaluated on a 4-class subset (**4MajCat**) of real-world surveillance videos: *Accidents, Explosions, Fighting,* and *Stealing* (split 70% train / 20% validation / 10% test).

### 1.5 Experimental Results

| Dataset & Setup | Metric | Original Paper Score | Your Implementation Score | Key Notes |
| :--- | :--- | :--- | :--- | :--- |
| **RAD (4-Class Road Anomalies)** | Accuracy / F1 | **92.20%** / **92.1%** | — | Highest detection on *Car Fire* (92.5% acc.) and *Road Accident / Snatching* (92.2% acc.). |
| **UCF-Crime (4 Major Categories)** | Accuracy | **86.20%** | **78.20%** | Outperforms 5 prior SOTA baselines (62.04%–81.01%). |
| **UCF-Crime (4 Major Categories)** | Precision / Recall / F1 | **86.2%** / **86.8%** / **86.5%** | **78.2%** / **76.9%** / **76.5%** | Matches the paper's `DenseNet201 + BiLSTM` ablation benchmark (78.5% acc.). |
| **Cross-Dataset (UCF $\rightarrow$ RAD)** | Accuracy / F1 | **85.30%** / **83.8%** | — | Demonstrates strong cross-environment generalization. |
| **Cross-Dataset (RAD $\rightarrow$ UCF)** | Accuracy / F1 | **82.70%** / **82.1%** | — | Slight drop due to higher scene complexity in UCF-Crime. |

## 2. Paper 2: Fire-Swin Transformer Hybrid Model (TDCNN-FM-ST)

**Citation:** Abdulrahman Alshalawi, Wadood Abdul, and Ghulam Muhammad, *"Fire Swin: Video Anomaly Detection Using a Hybrid Model with Convolutional Layers, Fire Module, and Swin Transformer,"* **Journal of Engineering Research**, vol. 14, pp. 811–819, 2026.

### 2.1 Problem Statement

* **Scale & Human Error:** Over one billion surveillance cameras operate worldwide; human observers monitoring nine displays simultaneously miss up to 60% of target anomalous events.
* **Limitations of Existing VAD Paradigms:**
  * *One-class classifiers* (e.g., OC-SVM) overfit on imbalanced normal/abnormal data and trigger high false alarms.
  * *Unsupervised methods* struggle to model complex real-world normal distributions.
  * *Pure Vision Transformers (ViT)* lack local spatial inductive bias and incur quadratic computational complexity on high-resolution video frames, while *CNN-RNN hybrids* struggle to capture long-range temporal dependencies efficiently.

### 2.2 Proposed Solution

* **Weakly Supervised Hybrid Architecture (`TDCNN-FM-ST`):** Combines **Time-Distributed Convolutional Layers** for local spatiotemporal extraction, a **SqueezeNet Fire Module** for lightweight parameter compression, and a **Swin Transformer** for hierarchical shifted-window self-attention using video-level labels.

### 2.3 Model Architecture

1. **Preprocessing & Snippet Generation:** Extracts frames by sampling **1 frame and skipping 2 frames** (to eliminate redundant consecutive frames), resizes frames to $256 \times 256 \times 3$, and groups them into snippets of $T = 20$ **frames**.
2. **Time-Distributed Convolutional Layers (TDCNN):** Three sequential `TimeDistributed(Conv2D)` layers with **16, 32, and 3 filters** ($3 \times 3$ kernels) paired with `TimeDistributed(BatchNormalization)` extract local spatial features across frames while preserving temporal structure.
3. **Fire Module (FM):** Adapted from SqueezeNet to compress features and reduce computational complexity:
   * **Squeeze Layer:** $1 \times 1$ convolution with $S = 16$ channels acting as a bottleneck.
   * **Expand Layer:** Parallel $1 \times 1$ ($E_1 = 64$ channels) and $3 \times 3$ ($E_2 = 64$ channels) convolutions concatenated into a 128-channel feature map.
4. **Swin Transformer (ST):** Divides the compressed feature map into $2 \times 2$ patches (embedding dimension $= 64$) and processes them through **4 hierarchical stages** using alternating Window Multi-Head Self-Attention (W-MSA) and Shifted-Window Multi-Head Self-Attention (SW-MSA, `window_size = 2`, `shift_size = 1`, `MLP = 256`, `dropout = 0.03`).
5. **Classification Head & Training:** `GlobalAveragePooling` followed by a `Sigmoid` (binary, threshold $= 0.5$) or `Softmax` (4-class) classifier. Trained with `RMSprop` ($\text{lr} = 0.001$, $\text{weight\_decay} = 0.0001$), `glorot_uniform` initialization, batch size $8$, and $50$ epochs with early stopping.

### 2.4 Datasets Used

* **UCF-Crime Dataset (1,900 Videos / 128 Hours):**
  * **Binary Setup:** 950 Normal videos vs. 950 Anomalous videos spanning all **13 real-world anomaly classes** (*Abuse, Arrest, Arson, Assault, Burglary, Robbery, Shooting, Explosion, Stealing, Fighting, Road Accident, Shoplifting, Vandalism*).
  * **4-Class Setup:** 600 balanced videos (150 per class) categorized into **Normal**, **Theft** (*Burglary, Robbery, Stealing, Shoplifting*), **Violence** (*Abuse, Arrest, Assault, Fighting, Shooting*), and **Vandalism/Other** (*Arson, Road Accident, Explosion, Vandalism*).
* **CUHK Avenue Dataset:** 37 single-camera surveillance videos (16 training videos / 15,328 frames; 21 testing videos / 15,324 frames) capturing campus anomalies.

### 2.5 Experimental Results

| Dataset & Task | Metric | Original Paper Score | Your Implementation Score | Key Notes |
| :--- | :--- | :--- | :--- | :--- |
| **UCF-Crime (Binary)** | ROC-AUC | **92.20%** | **90.20%** | Beats all 8 prior SOTA models (77.92%–88.97% AUC) by 3.23%–14.28% (paper) / 1.23%–12.28% (yours). |
| **UCF-Crime (Binary)** | Accuracy / F1 | **91.50%** / **91.20%** | **90.90%** / **89.80%** | High precision and recall across diverse lighting and camera angles. |
| **UCF-Crime (4-Class)** | ROC-AUC | **87.66%** | **82.66%** | Categorizes *Normal, Theft, Violence,* and *Vandalism/Other*. |
| **UCF-Crime (4-Class)** | Accuracy / Macro F1 | **90.00%** / **89.20%** | **85.20%** / **83.20%** | Outperforms Solution 1 (BiLSTM-Attention) by +7.00% in accuracy and +6.70% in F1. |
| **CUHK Avenue (Binary)** | ROC-AUC | **94.40%** | — | Surpasses prior SOTA methods (86.20%–93.80%) by 0.6%–8.2%. |

## 3. Side-by-Side Comparison Summary

| Feature / Aspect | Paper 1: CRBA (Natha et al., 2025) | Paper 2: Fire-Swin (Alshalawi et al., 2026) |
| :--- | :--- | :--- |
| **Core Paradigm** | CNN + Recurrent Sequence Modeling + Temporal Attention | Time-Distributed CNN + SqueezeNet Compression + Vision Transformer |
| **Spatial Extractor** | Pre-trained `DenseNet201` ($224 \times 224$) | 3-Layer Time-Distributed `Conv2D` ($256 \times 256$) |
| **Bottleneck / Compression** | `GlobalAveragePooling2D` | SqueezeNet **Fire Module** ($1 \times 1$ Squeeze + $1 \times 1 / 3 \times 3$ Expand) |
| **Temporal / Global Modeling** | Stacked Bidirectional LSTM (`Bi-LSTM`) + Residual Attention | 4-Stage **Swin Transformer** (Shifted-Window Self-Attention) |
| **Frame Sampling** | 25 evenly spaced frames per video | 20-frame snippets (sample 1 frame, skip 2 frames) |
| **Optimizer & Loss** | `Adam` ($\text{lr}=10^{-4}$), Categorical Focal Loss | `RMSprop` ($\text{lr}=10^{-3}$), Binary / Categorical Cross-Entropy |
| **Datasets** | UCF-Crime (4MajCat) & Road Anomaly Dataset (RAD) | UCF-Crime (Binary & 4-Class) & CUHK Avenue |