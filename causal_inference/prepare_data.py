import pandas as pd
import os
import numpy as np

def prepare_combined_dataset(input_dir="data/split", output_path="causal_inference/combined_with_treatment.csv"):
    files = sorted([f for f in os.listdir(input_dir) if f.endswith(".csv")])
    dfs = [pd.read_csv(os.path.join(input_dir, f)) for f in files]
    full_df = pd.concat(dfs, axis=0).reset_index(drop=True)

    # Simulate treatment assignment (random 0 or 1)
    #full_df["post_discharge_program"] = np.random.binomial(1, 0.5, size=len(full_df))
    # Simulate a real intervention: only older, high-glucose patients get it
    high_risk = (
        (full_df["age"] >= full_df["age"].median()) &  # older than median
        (full_df["num_lab_procedures"] > 40) &         # proxy for complexity
        (full_df["time_in_hospital"] > 4)              # longer stays
    )
    full_df["post_discharge_program"] = high_risk.astype(int)
    
    full_df.to_csv(output_path, index=False)
    print(f"✅ Combined dataset with treatment saved to {output_path}")

if __name__ == "__main__":
    prepare_combined_dataset()
