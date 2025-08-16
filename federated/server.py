import flwr as fl
from flwr.server import ServerConfig
import csv
import os

global_acc_log = []

def fit_config(rnd: int):
    print(f"\n--- ROUND {rnd} ---")
    return {"server_round": rnd}  # Pass round number to clients

# Aggregates client metrics (accuracy)
def aggregate_accuracy(results):
    accs = [m["accuracy"] for _, m in results]
    avg_acc = sum(accs) / len(accs)
    print(f"🌐 Global Accuracy (Round {len(global_acc_log)+1}): {avg_acc:.4f}")
    global_acc_log.append((len(global_acc_log)+1, avg_acc))
    return {"accuracy": avg_acc}

def main():
    strategy = fl.server.strategy.FedAvg(
        on_fit_config_fn=fit_config,
        evaluate_metrics_aggregation_fn=aggregate_accuracy,
    )

    config = ServerConfig(num_rounds=5)  # Increase rounds
    fl.server.start_server(
        server_address="localhost:8080",
        config=config,
        strategy=strategy
    )

    # Save global accuracy results
    os.makedirs("results", exist_ok=True)
    with open("results/global_accuracy_log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["round", "accuracy"])
        writer.writerows(global_acc_log)

if __name__ == "__main__":
    main()
