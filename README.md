# Fed-Health: Federated Learning & Causal Analysis on Diabetes Readmission

> **Author**: Sakthe Balan, Akshay V  
> **Goal**: Predict and understand patient readmission using federated learning, causal inference, GAN-based data augmentation, and active learning strategies across distributed hospitals.

---

## Project Overview

This project simulates a realistic healthcare scenario with sensitive patient data distributed across **5 hospitals**.  
We explore multiple stages of machine learning and AI to improve readmission prediction while preserving privacy and reducing labeling cost.

---

## Folder Structure

```
Fed-Health/
├── data/
│   └── raw/              # Original diabetic_data.csv
│   └── split/            # Preprocessed hospital-specific datasets
├── federated/            # Flower-based federated learning code
├── causal_inference/     # EconML-based ATE/CATE estimation
├── gan_module/           # CTGAN for synthetic augmentation
├── active_learning/      # Manual active learning implementation
└── results/              # Plots, logs, evaluation CSVs
```

---

## Phases & Results

### Phase 1: Federated Learning (Logistic Regression)
- Simulated 5 clients using Flower
- Accuracy plateaued at: **91.4%**
- Privacy preserved: no raw data sharing

### Phase 2: Causal Inference
- Estimated **Average Treatment Effect (ATE)** using `EconML`
- Best ATE ≈ **+0.0414** (binary treatment: insulin vs no insulin)
- Saved **CATE results** to CSV for personalization

### Phase 3: GAN-based Augmentation
- Trained **CTGAN** on hospital_C data
- Synthetic samples improved F1-Score from **0.0078 → 0.0112**
- Augmented data helped slightly improve rare class recall

### Phase 4: Active Learning
- Manually implemented **uncertainty sampling** (no `modAL`)
- Selected top-150 uncertain samples for labeling
- Accuracy improved from **88.1% → 91.3%**
- Precision on rare class jumped to **46%**

---

## Tech Stack

- **Python** 3.12 (venv)
- `scikit-learn`, `pandas`, `flwr`, `econml`, `sdv`, `matplotlib`
- Modular scripts, reproducible outputs
- Synthetic data: `CTGAN`, `rdt`
- Manual active learning via `uncertainty = |0.5 - p|`

---

## How to Run

### 1. Preprocess & split data

```bash
python scripts/preprocess_and_split.py
```

### 2. Run Federated Learning

Terminal 1:
```bash
python federated/server.py
```

Terminals 2–6:
```bash
python federated/client_template.py 0  # repeat for clients 1–4
```

### 3. Run Causal Inference

```bash
python causal_inference/prepare_data.py
python causal_inference/estimate_ate.py
```

### 4. Train CTGAN & Augment

```bash
python gan_module/train_ctgan.py
python gan_module/augment_and_evaluate.py
```

### 5. Active Learning

```bash
python active_learning/active_learn_and_evaluate.py
```

---

## Key Takeaways

-  Protected patient privacy via federated learning
-  Quantified treatment effects for interpretability
-  Boosted generalization with synthetic GAN samples
-  Reduced human labeling effort with active learning

---

## Author Note

This is part of a resume-worthy DS project to demonstrate real-world federated AI pipelines, causal reasoning, and data-efficient learning strategies — designed for both **impact** and **explainability**.

