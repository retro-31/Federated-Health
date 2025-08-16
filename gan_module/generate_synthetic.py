from ctgan import CTGAN
import pandas as pd
import pickle
import os

def generate_samples(model_path="gan_module/ctgan_model.pkl", num_samples=500, output_path="gan_module/synthetic_hospital_C.csv"):
    with open(model_path, "rb") as f:
        model = pickle.load(f)

    synthetic_data = model.sample(num_samples)

    # Add the target label back
    synthetic_data["readmitted"] = 1

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    synthetic_data.to_csv(output_path, index=False)

    print(f"✅ Generated {num_samples} synthetic patients to {output_path}")

if __name__ == "__main__":
    generate_samples()
