import flwr as fl
import pandas as pd
import numpy as np
import sys
import os
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

hospital_id = int(sys.argv[1])  # pass 0–4 from CLI

class HospitalClient(fl.client.NumPyClient):
    def __init__(self, csv_path):
        df = pd.read_csv(csv_path)
        self.X = df.drop(columns=['readmitted'])
        self.y = df['readmitted']
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )
        self.model = LogisticRegression(max_iter=1000)
        self.model.fit(self.X_train, self.y_train)  # Ensure model has real weights

    def get_parameters(self, config):
        return [self.model.coef_.flatten(), self.model.intercept_]

    def set_parameters(self, parameters):
        coef, intercept = parameters
        self.model.coef_ = np.array(coef).reshape(1, -1)
        self.model.intercept_ = np.array(intercept)
        self.model.classes_ = np.array([0, 1])

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.model.fit(self.X_train, self.y_train)
        return self.get_parameters(config), len(self.X_train), {}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        preds = self.model.predict(self.X_test)
        acc = accuracy_score(self.y_test, preds)

        # Round logging
        os.makedirs("results/clients", exist_ok=True)
        round_num = config.get("server_round", len(open(f'results/clients/client_{hospital_id}_log.txt').readlines()) + 1)
        with open(f"results/clients/client_{hospital_id}_log.txt", "a") as f:
            f.write(f"Round {round_num}: Accuracy = {acc:.4f}\n")

        return float(acc), len(self.X_test), {"accuracy": float(acc)}

def run_client(hospital_id):
    file_path = f"data/split/hospital_{chr(65 + hospital_id)}.csv"
    client = HospitalClient(file_path)
    fl.client.start_numpy_client(server_address="localhost:8080", client=client)

if __name__ == "__main__":
    run_client(hospital_id)
