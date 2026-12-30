# federated-pneumonia-detection-
Privacy-preserving chest X-ray pneumonia detection using Federated Learning (PyTorch + Flower) across non-IID hospital silos, paired with Grad-CAM explainability heatmaps and automated clinical summaries.
# Privacy-Preserving Pneumonia Detection via Federated Learning & Grad-CAM

A cross-silo **Federated Learning (FL)** prototype built with **PyTorch** and **Flower (`flwr`)** that trains a chest X-ray pneumonia classifier across 3 simulated hospitals with skewed (non-IID) patient distributions—without centralizing sensitive medical images.

![Grad-CAM Visual Explanation](gradcam_result.png)

---

## Why This Project?
In real-world healthcare, hospitals cannot freely pool patient X-rays into one central database due to privacy regulations (like HIPAA/GDPR) and data silos. Furthermore, different clinics see different patient mixes. This project demonstrates how **Federated Averaging (`FedAvg`)** allows multiple hospitals to collaboratively train a shared diagnostic model while keeping raw scans local, paired with **Grad-CAM** visual explanations so clinicians can verify *where* the model is looking.

---

## System Architecture

```text
+-------------------+      +-------------------+      +-------------------+

|    Hospital 0     |      |    Hospital 1     |      |    Hospital 2     |
|  (Mostly Normal)  |      |    (Balanced)     |      |(Mostly Pneumonia) |
+---------+---------+      +---------+---------+      +---------+---------+

          |                          |                          |
          |  Local Training (MobileNetV2) — Raw X-Rays Stay Private
          v                          v                          v
     [Weights W0]               [Weights W1]               [Weights W2]
          \                          |                          /
           +-------------------------+-------------------------+
                                     |
                                     v
                     +-------------------------------+

                     |  Central Aggregation Server   |
                     |    (Flower FedAvg Strategy)   |
                     +---------------+---------------+
                                     |
                                     v
                     +-------------------------------+

                     |  Global Model + Grad-CAM XAI  |
                     | (Heatmap & Clinical Summary)  |
                     +-------------------------------+
```

---

## Results & Progression Across Rounds
* **Model Backbone:** Pretrained MobileNetV2 (`224 × 224` resolution)
* **Federated Strategy:** `FedAvg` across 3 non-IID hospital clients
* **Round 0 (Initial Weights):** `0.3187` ROC-AUC
* **Round 1:** `0.9286` ROC-AUC
* **Round 2:** `0.9482` ROC-AUC
* **Round 3 (Final Global Model):** **`0.9595` (`95.95%`) ROC-AUC**

---

## Tech Stack
* **Deep Learning & Federated Learning:** PyTorch, Torchvision, Flower (`flwr`)
* **Computer Vision & Explainability:** OpenCV, Grad-CAM, Matplotlib, Pillow
* **Evaluation & Data:** Scikit-Learn (`roc_auc_score`), NumPy, KaggleHub

---

*Disclaimer: This project is a research and educational portfolio prototype built on public benchmark data. It is not intended for clinical diagnosis or medical decision-making.*
