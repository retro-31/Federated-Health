import pandas as pd
from econml.dml import CausalForestDML
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split

def run_causal_estimation(path="causal_inference/combined_with_treatment.csv"):
    df = pd.read_csv(path)

    X = df.drop(columns=["readmitted", "post_discharge_program"])
    T = df["post_discharge_program"]
    y = df["readmitted"]

    # Train/test split
    X_train, X_test, T_train, T_test, y_train, y_test = train_test_split(X, T, y, test_size=0.2, random_state=42)

    # Model
    model = CausalForestDML(
        model_t=RandomForestClassifier(n_estimators=100),
        model_y=RandomForestRegressor(n_estimators=100),
        discrete_treatment=True,
        random_state=0,
    )

    model.fit(Y=y_train, T=T_train, X=X_train)

    # Estimate treatment effect (ATE)
    ate = model.ate(X_test)
    print(f"\n✅ Average Treatment Effect (ATE): {ate:.4f}")

    # Estimate individual treatment effects (CATE)
    cate = model.effect(X_test)
    df_cate = pd.DataFrame({"CATE": cate})
    df_cate.to_csv("causal_inference/cate_results.csv", index=False)
    print(f"✅ CATE values saved to causal_inference/cate_results.csv")

if __name__ == "__main__":
    run_causal_estimation()
