from ctgan import CTGAN
import pandas as pd
import os
import pickle

def train_gan(input_path="data/split/hospital_C.csv", model_path="gan_module/ctgan_model.pkl"):
    df = pd.read_csv(input_path)

    # Focus on minority class only (readmitted = 1)
    minority = df[df['readmitted'] == 1]

    # Drop target for training
    features = minority.drop(columns=['readmitted'])

    model = CTGAN(epochs=300)
    model.fit(features)

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump(model, f)

    print(f"✅ CTGAN model trained and saved to {model_path}")

if __name__ == "__main__":
    train_gan()
