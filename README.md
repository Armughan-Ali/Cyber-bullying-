# FedMeta-TLM: Federated Meta-Learning Cyberbullying Detection Framework

This repository implements **FedMeta-TLM**, a privacy-preserving and generalizable cyberbullying detection pipeline that integrates:

- **Transformer-based contextual embeddings** (BERT, RoBERTa, XLNet, BART)
- **Ensemble feature fusion**
- **Federated Learning (FedAvg)**
- **Meta-Learning (MAML) for rapid adaptation**
- **LightGBM** final classifier for high-performance prediction

The code is modular, with separate files for:
- Data loading
- Preprocessing
- Model architecture
- Federated learning
- MAML
- Feature extraction
- LightGBM classification
- Main training script

---

## 📁 Project Structure

```
│
├── config.py
├── data_utils.py
├── models.py
├── fedavg.py
├── maml.py
├── extract_lightgbm.py
├── train_fedmeta.py
├── README.md
│
└── dataset.csv        # Your dataset (upload yourself)
```

---

## 🚀 Features

### ✔ Transformer Ensemble
Extracts rich contextual embeddings using:
- BERT
- RoBERTa
- XLNet
- BART  
All embeddings are merged via learnable weighted fusion.

### ✔ Privacy-Preserving Federated Learning
- No data leaves local clients.
- Model updates are aggregated using **FedAvg**.

### ✔ Meta-Learning (MAML)
- Allows fast adaptation to new users, platforms, or unseen cyberbullying types.
- Enhances cross-dataset generalization.

### ✔ LightGBM Classification
- Uses frozen transformer encoder features.
- Efficient, interpretable, and high performing.

---

## 📦 Installation

```bash
pip install torch transformers pandas scikit-learn lightgbm joblib
```

---

## 📥 Preparing Your Dataset

Place your dataset in CSV format:

```
dataset.csv
```

The script automatically detects common column names:

### Text columns:
```
text, comment_text, content, message, tweet, comment
```

### Label columns:
```
label, toxic, target, class, is_bullying
```

If your dataset uses different column names, rename them or modify:

```python
load_csv_data() in train_fedmeta.py
```

---

## ▶️ Running the Full Pipeline

### **1. Train Federated + MAML Model**

```bash
python train_fedmeta.py
```

This will:
- Load dataset
- Split into clients
- Run Federated Training (FedAvg)
- Perform MAML meta-learning
- Save final model:
```
fedmeta_tlm_encoder_classifier.pt
```

---

### **2. Train LightGBM on Frozen Encoder Features**

After training the encoder, run:

```bash
python extract_lightgbm.py
```

This script:
- Extracts embeddings for train/test sets
- Trains LightGBM
- Saves final model:
```
lightgbm_fedmeta_tlm.pkl
```

---

## 🧪 Example Results (from research paper)

Using Jigsaw, Cyberbullying Classification, and Formspring datasets:

| Dataset | Accuracy | F1-score | AUC |
|---------|----------|---------|------|
| D1 | 98.54% | 98.14% | 0.990 |
| D2 | 98.11% | 97.75% | 0.981 |
| D3 | 99.67% | 99.45% | 0.997 |

---

## 📌 Notes

- The architecture supports **non-IID splits** for realistic federated environments.
- MAML tasks use client datasets for support/query splits.
- LightGBM achieves top-tier performance once encoder features are extracted.

---

---

## ⭐ Acknowledgment

Based on the research paper:

**“FedMeta-TLM: A Privacy-Preserving and Generalizable Federated Meta-Learning Framework for Cyberbullying Detection.”**

