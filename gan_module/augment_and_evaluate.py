import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, classification_report

def evaluate_model(df, name="original"):
    X = df.drop(columns=["readmitted"])
    y = df["readmitted"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # ✅ Feature scaling to avoid convergence warning
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Model
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)

    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"\n📊 {name}")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print("🔍 Classification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    return acc, f1

def run_evaluation():
    real_path = "data/split/hospital_C.csv"
    synth_path = "gan_module/synthetic_hospital_C.csv"

    # Load datasets
    real_df = pd.read_csv(real_path)
    synth_df = pd.read_csv(synth_path)

    # ✅ Evaluate original model
    evaluate_model(real_df, name="Original (hospital_C)")

    # ✅ Combine synthetic + real data
    merged_df = pd.concat([real_df, synth_df], ignore_index=True)

    # ✅ Evaluate augmented model
    evaluate_model(merged_df, name="Augmented (with GAN synthetic data)")

if __name__ == "__main__":
    run_evaluation()
