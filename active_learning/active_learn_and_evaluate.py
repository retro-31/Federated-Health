import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report

def run_manual_active_learning(path="data/split/hospital_C.csv", n_query=150):
    df = pd.read_csv(path)

    # Prepare features and labels
    X = df.drop(columns=["readmitted"])
    y = df["readmitted"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Initial small training set
    init_idx = np.random.choice(len(X_train_scaled), 200, replace=False)
    X_init = X_train_scaled[init_idx]
    y_init = y_train.iloc[init_idx]

    # Remaining pool
    mask = np.ones(len(X_train_scaled), dtype=bool)
    mask[init_idx] = False
    X_pool = X_train_scaled[mask]
    y_pool = y_train.iloc[mask].reset_index(drop=True)

    # Train initial model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_init, y_init)

    # Evaluation before active learning
    y_pred = model.predict(X_test_scaled)
    print("\n📊 BEFORE Active Learning")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"F1-Score: {f1_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred, zero_division=0))

    # --- Uncertainty sampling ---
    probs = model.predict_proba(X_pool)
    uncertainty = np.abs(probs[:, 1] - 0.5)
    uncertain_idx = np.argsort(uncertainty)[:n_query]

    # Simulate "labeling" those uncertain cases
    X_new = X_pool[uncertain_idx]
    y_new = y_pool.iloc[uncertain_idx]

    # Retrain model with added samples
    X_combined = np.concatenate([X_init, X_new])
    y_combined = pd.concat([y_init, y_new], ignore_index=True)

    model.fit(X_combined, y_combined)

    # Evaluation after active learning
    y_pred_after = model.predict(X_test_scaled)
    print("\n📊 AFTER Active Learning (added most uncertain samples)")
    print(f"Accuracy: {accuracy_score(y_test, y_pred_after):.4f}")
    print(f"F1-Score: {f1_score(y_test, y_pred_after):.4f}")
    print(classification_report(y_test, y_pred_after, zero_division=0))

if __name__ == "__main__":
    run_manual_active_learning()
