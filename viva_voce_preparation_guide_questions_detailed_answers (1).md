# Viva-Voce Preparation Guide: AI-Powered Surveillance Systems for Anomaly Detection

**Candidate:** Sumit Kumar (Roll No.: 123108014)

**Supervisor:** Dr. Mohit Dua

**Evaluated Architectures:**

1. **Solution 1 (CRBA):** `DenseNet201` + Stacked `Bi-LSTM` + Residual Temporal Multi-Attention (*Sensors*, 2025)
2. **Solution 2 (Fire-Swin):** Time-Distributed CNN (`TDCNN`) + SqueezeNet `Fire Module` + `Swin Transformer` (*Journal of Engineering Research*, 2026)

## Section 1: Problem Statement, Motivation & Fundamentals

### Q1. Why is Video Anomaly Detection (VAD) much harder than standard image classification or action recognition?

**Detailed Answer:**

1. **Spatiotemporal Dual Dependency:** Standard image classification only requires spatial understanding (what objects are present in a single frame). VAD requires understanding both **spatial appearance** (e.g., smoke, fire, weapons) and **temporal evolution** (e.g., sudden erratic movement, collisions, physical fights across consecutive frames).
2. **Extreme Class Imbalance & Rarity:** In real-world CCTV streams, normal activity accounts for >95% of footage, while anomalies are brief, sudden, and rare.
3. **Contextual Ambiguity:** An action can be normal in one context and anomalous in another (e.g., running in a park is normal; running rapidly inside a bank or hospital corridor may indicate panic or robbery).
4. **Environmental Noise:** Surveillance footage suffers from low resolution, varying day/night lighting, camera shake, crowd density, and occlusions.

### Q2. Why can't we rely on human operators or traditional computer vision (HOG, SIFT, Optical Flow + SVM) for modern surveillance?

**Detailed Answer:**

* **Human Fatigue:** Empirical human-factors studies cited in the literature show that a human security operator watching 9 surveillance screens simultaneously misses up to **60% of target anomalous events** due to cognitive fatigue and attention lapses.
* **Limitations of Handcrafted Features:** Traditional methods (HOG, SIFT, HOF) rely on manually engineered edge/motion descriptors. They break down when camera angles, illumination, or background clutter change, and they cannot capture high-level semantic context. Deep learning automates hierarchical spatiotemporal feature extraction end-to-end.

### Q3. What is the difference between Supervised, Unsupervised, One-Class, and Weakly Supervised Anomaly Detection?

**Detailed Answer:**

* **One-Class Classification (OCC):** Trained *only* on normal videos (e.g., One-Class SVM, Autoencoders) to learn a boundary of "normality." Any deviation at test time is flagged as an anomaly. *Drawback:* High false alarm rate when unseen normal behaviors (like a new delivery truck) appear.
* **Fully Supervised:** Requires frame-by-frame annotations (exact start and end timestamps of every anomaly). *Drawback:* Extremely expensive and time-consuming to annotate hundreds of hours of video.
* **Weakly Supervised (Used in Fire-Swin):** Uses **video-level labels** only (i.e., the whole video clip is labeled "Normal" or "Anomaly" without annotating individual frames). This drastically reduces annotation effort while achieving high accuracy.

## Section 2: Solution 1 — DenseNet201 + BiLSTM + Multi-Attention (CRBA)

### Q4. Why did you choose `DenseNet201` over `ResNet50` or `VGG16` as the spatial backbone in Solution 1?

**Detailed Answer:**

In `DenseNet201`, every layer inside a dense block receives concatenated feature maps from *all* preceding layers:

$$
x_l = H_l([x_0, x_1, \dots, x_{l-1}])
$$

This provides three major benefits for surveillance frames:

1. **Maximum Feature Reuse:** Low-level edge/texture features (useful for detecting smoke, blood, or weapons) are preserved and directly accessible to deeper semantic layers.
2. **Stronger Gradient Flow:** Direct shortcut paths eliminate vanishing gradients during fine-tuning.
3. **Parameter Efficiency:** Because feature maps are concatenated rather than summed, layers require fewer filters, making DenseNet more compact and resistant to overfitting on smaller video subsets.

### Q5. Why use a **Bidirectional** LSTM (`Bi-LSTM`) instead of a standard unidirectional `LSTM`?

**Detailed Answer:**

* A standard unidirectional `LSTM` processes video frames strictly forward in time ($t = 1 \rightarrow T$), meaning its prediction at frame $t$ only knows past context ($h_t$).
* A **Bi-LSTM** runs two parallel recurrent layers: one forward ($h_t$, past-to-future) and one backward ($h'_t$, future-to-past), concatenating their hidden states ($o_t = f(w_5 h_t + w_6 h'_t)$).
* In video analysis, knowing what happens *immediately after* an event (e.g., people scattering after an explosion or a person falling after an assault) helps disambiguate whether an earlier movement was benign or anomalous.

### Q6. Explain the role and math of the Temporal Multi-Attention Mechanism in Solution 1.

**Detailed Answer:**

In a 25-frame video clip, many frames may simply show an empty road or people walking normally before the anomaly occurs. Without attention, `Bi-LSTM` treats all 25 time steps with equal importance.

* The attention layer takes the Bi-LSTM hidden states $H_t$ and computes a relevance score:

  $$
  r_t = \tanh(W H_t + b)
  $$

* It then normalizes these scores across all frames using a Softmax function to get attention weights $A_t$:

  $$
  A_t = \frac{\exp(w_t r_t)}{\sum_{k=1}^{N} \exp(w_k r_k)}
  $$

* Frames containing the actual anomaly receive weights close to $1$, while normal background frames receive weights near $0$, sharpening the final representation.

### Q7. Why did you use **Categorical Focal Loss** instead of standard Cross-Entropy Loss in Solution 1?

**Detailed Answer:**

In UCF-Crime, certain classes (like *Road Accidents* or *Fighting*) have distinct motion patterns, while others (like *Stealing* or *Shoplifting*) are subtle and imbalanced. Standard Cross-Entropy treats easy and hard examples equally, allowing easy-to-classify examples to dominate the gradient updates. **Categorical Focal Loss**:

$$
\mathcal{L}_{FL} = -\alpha (1 - p_t)^\gamma \log(p_t)
$$

adds a modulating factor $(1 - p_t)^\gamma$ (with $\gamma = 2.0, \alpha = 0.25$) that down-weights well-classified ("easy") frames and forces the network to focus its learning on hard, ambiguous anomaly frames.

## Section 3: Solution 2 — TDCNN + Fire Module + Swin Transformer (Fire-Swin)

### Q8. What are **Time-Distributed Convolutional Layers** (`TimeDistributed(Conv2D)`), and why use them before the Transformer?

**Detailed Answer:**

* **Why Time-Distributed?** A standard 2D CNN operates on a single image $(H, W, C)$. Wrapping `Conv2D` in a `TimeDistributed` layer applies the **exact same convolutional filter weights independently to every frame** in the 20-frame snippet $(T, H, W, C)$, preserving the temporal ordering while extracting spatial features.
* **Why before the Swin Transformer?** Pure Vision Transformers lack spatial inductive bias (translation equivariance and local neighborhood awareness) and perform poorly on small/medium datasets. Using three `TimeDistributed(Conv2D)` layers (16, 32, and 3 filters of size $3 \times 3$) first extracts clean local spatial edges and textures before self-attention models global relationships.

### Q9. What is a **Fire Module**, and why is it critical in this architecture?

**Detailed Answer:**

Introduced in *SqueezeNet*, the **Fire Module** compresses feature dimensionality without sacrificing spatial accuracy. It consists of two sub-layers:

1. **Squeeze Layer:** Uses $1 \times 1$ convolutions with $S = 16$ filters to act as a channel-wise bottleneck, drastically reducing the number of input channels and parameters.
2. **Expand Layer:** Feeds the squeezed representation into two parallel branches—a $1 \times 1$ convolution ($E_1 = 64$ filters) to capture cross-channel correlations, and a $3 \times 3$ convolution ($E_2 = 64$ filters) to capture multi-scale spatial patterns—and concatenates them ($128$ channels).

**Why it matters:** Without Fire Module compression, feeding high-resolution ($256 \times 256$) spatiotemporal feature maps directly into a Transformer causes a massive parameter and memory explosion.

### Q10. How does a **Swin Transformer** differ from a standard Vision Transformer (`ViT`), and what is "Shifted Window" attention?

**Detailed Answer:**

1. **Computational Complexity ($\mathcal{O}(N)$ vs. $\mathcal{O}(N^2)$):** Standard `ViT` computes global self-attention between *every* patch and *every other* patch across the entire image, which scales quadratically ($\mathcal{O}(N^2)$) with image resolution. The Swin Transformer restricts self-attention to small local non-overlapping windows (here, `window_size = 2`), making complexity **linear** ($\mathcal{O}(N)$) with respect to image size.
2. **Shifted Window Mechanism (`SW-MSA`):** Computing attention strictly inside isolated windows prevents information flow across window boundaries. To solve this, consecutive Swin blocks alternate between **Regular Window Attention (`W-MSA`)** and **Shifted Window Attention (`SW-MSA`)**, where the window grid is shifted by $\lfloor M/2 \rfloor$ (`shift_size = 1`). This creates cross-window connections while keeping computation fast.
3. **Hierarchical Feature Maps:** Through **Patch Merging** layers between stages 1–4, Swin progressively downsamples spatial resolution and doubles channel dimensions (similar to CNN pyramids), enabling multi-scale object detection.

### Q11. Explain your preprocessing choices in Solution 2: why sample 1 frame and skip 2 frames ($T=20$)?

**Detailed Answer:**

Surveillance cameras typically record at 25–30 FPS, meaning consecutive frames ($t, t+1, t+2$) are nearly identical. Processing every single frame wastes GPU memory and introduces temporal redundancy. By taking **1 frame and skipping 2 frames** (an effective stride of 3) across a 20-frame snippet ($T=20$), each snippet spans ~2–2.5 seconds of real-world action—long enough to capture the full motion of an assault, collision, or theft while cutting preprocessing and training load by 66%.

## Section 4: Experimental Results, Comparative Analysis & Metrics

### Q12. Walk us through your exact experimental results for both models. Which performed better and why?

**Detailed Answer:**

| Model Architecture | Dataset & Task | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Solution 1:** `DenseNet201 + BiLSTM-Attention` | UCF-Crime (4 Major Categories) | **78.20%** | **78.2%** | **76.9%** | **76.5%** | — |
| **Solution 2:** `TDCNN-FM-Swin Transformer` | UCF-Crime (4-Class) | **85.20%** | — | — | **83.20%** | **82.66%** |
| **Solution 2:** `TDCNN-FM-Swin Transformer` | UCF-Crime (Binary) | **90.90%** | **91.95%** | **89.68%** | **89.80%** | **90.20%** |

**Why Solution 2 Outperformed Solution 1 (+7.00% Multi-Class Accuracy & +6.70% F1):**

1. **Sequential Bottleneck vs. Parallel Self-Attention:** `Bi-LSTM` compresses all spatial information into a single 1D pooled vector per frame before modeling time, losing fine spatial-region interactions. `TDCNN-FM-Swin` preserves 2D spatial patch grids and models spatiotemporal dependencies simultaneously via shifted-window self-attention.
2. **Multi-Scale Representation:** The 4-stage hierarchical patch merging in Swin captures both small localized cues (a handgun or spark) and large scene-level cues (crowds scattering or vehicle collisions).

### Q13. Why is **ROC-AUC** preferred over simple **Accuracy** as the primary metric in Video Anomaly Detection?

**Detailed Answer:**

In imbalanced datasets, a naive model that predicts "Normal" 90% of the time can still achieve 90% accuracy while missing every single crime. **ROC-AUC** (Area Under the Receiver Operating Characteristic Curve) evaluates the trade-off between **True Positive Rate (Recall)** and **False Positive Rate** across *all possible classification thresholds* ($0 \rightarrow 1$), rather than relying on a single fixed cutoff (such as $0.5$). An AUC of **90.20%** proves the model reliably ranks anomalous snippets higher than normal snippets regardless of threshold tuning.

### Q14. Why is there a small difference (~2% on Binary, ~5–8% on Multi-Class) between your replicated results and the numbers published in the original papers?

**Detailed Answer:**

*(Examiners love this question because it tests honesty and experimental rigor!)*

1. **Dataset Subset & Split Sampling:** In UCF-Crime multi-class experiments, the full 1,900-video dataset is subsampled into balanced categories (e.g., 600 videos across 4 classes in Fire-Swin). Slight differences in random train/validation/test video splits or video clip cropping lead to natural 2–5% variance.
2. **Hardware & Batch Constraints:** Due to local GPU memory limits, training batch sizes and fine-tuning depths (freezing lower layers of `DenseNet201` vs. full end-to-end unfreezing) affect convergence.
3. **Validation Against Baselines:** Even with this minor variance, my binary Fire-Swin implementation (**90.20% AUC**) outperforms all eight prior state-of-the-art baselines cited in the paper (which range from **77.92% to 88.97% AUC**), and my CRBA model (**78.20% accuracy**) beats prior 3D-CNN and LSTM baselines (**62.04%–75.70%**).

### Q15. Why did your `RMSprop` optimizer work better than `Adam` for the Fire-Swin Transformer?

**Detailed Answer:**

In the Fire-Swin architecture, gradients pass through both convolutional/Fire layers and shifted-window LayerNorm/Self-Attention layers, which have different gradient scales. `RMSprop` (with `lr = 0.001` and `weight_decay = 0.0001`) normalizes gradients using a moving average of squared gradients without momentum overshoot, preventing early instability in self-attention weights and improving binary AUC from ~89.1% (with Adam) to **>90.2%**.

## Section 5: Limitations, Edge Cases & Future Improvements

### Q16. Which anomaly classes were easiest and hardest for your models to classify, and why?

**Detailed Answer:**

* **Easiest Classes (`Fighting`, `Explosions`, `Arson`):** These exhibit dramatic, high-contrast visual and motion signatures (bright flames, dense smoke, rapid multi-person limb movements) that both convolutional filters and self-attention windows easily isolate.
* **Hardest Classes (`Stealing`, `Shoplifting`, `Burglary`):** Subtle property crimes look visually almost identical to normal shopping or walking behavior—often involving just a small hand movement concealing an item—leading to higher confusion with the *Normal* class.

### Q17. What are the main limitations of your current system, and how would you deploy it in a real-world smart city?

**Detailed Answer:**

1. **Video-Level vs. Frame-Level Localization:** Currently, the models classify 20-frame snippets or whole clips (classification), rather than drawing bounding boxes around the exact person or vehicle causing the anomaly (spatial localization).
2. **Computational Latency:** Processing $256 \times 256$ frames through a 4-stage Swin Transformer is compute-heavy for low-power edge CCTV cameras.
3. **Concrete Future Upgrades:**

   * **Keyframe Filtering:** Use **Cosine Similarity** or **Euclidean Distance** between consecutive frames during preprocessing to drop static, unchanged frames before running the neural network.
   * **Object-Aware Tracking:** Pair the anomaly classifier with **YOLOv8 / DeepSORT** so that once an anomaly is triggered, bounding boxes isolate the exact suspect or crashed vehicle.
   * **Edge Optimization:** Apply **FP16 quantization** or **TensorRT** pruning to run real-time inference at 30 FPS on edge devices like NVIDIA Jetson.

## Quick Last-Minute Revision Checklist (Key Numbers to Remember)

* **Dataset:** **UCF-Crime** (1,900 total videos, 128 hours, 13 real-world anomaly categories).
* **Solution 1 (`DenseNet201 + BiLSTM + Multi-Attention`):**

  * Input: **25 evenly spaced frames**, $224 \times 224$, `Adam` (`lr=1e-4`), **Categorical Focal Loss**.
  * **Your Results (4-Class UCF-Crime):** **78.20%** Accuracy | **78.2%** Precision | **76.9%** Recall | **76.5%** F1-Score.

* **Solution 2 (`TDCNN + Fire Module + Swin Transformer`):**

  * Input: **20-frame snippets** ($T=20$, take 1 frame / skip 2), $256 \times 256$, `RMSprop` (`lr=0.001`), Fire Module ($S=16, E_1=64, E_2=64$), Swin (`patch=2x2`, `window=2`, `shift=1`, `embed_dim=64`, `dropout=0.03`).
  * **Your Binary Results (1,900 videos):** **90.20%** ROC-AUC | **90.90%** Accuracy | **89.80%** F1-Score.
  * **Your 4-Class Results (600 videos):** **82.66%** ROC-AUC | **85.20%** Accuracy | **83.20%** Macro F1-Score.

* **Net Gain (Solution 2 over Solution 1 on Multi-Class):** **+7.00% Accuracy** and **+6.70% F1-Score**.