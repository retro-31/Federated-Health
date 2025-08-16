import pandas as pd
import matplotlib.pyplot as plt
import os

# Navigate from federated/ to results/
log_path = os.path.join("..", "results", "global_accuracy_log.csv")

# Load data
df = pd.read_csv(log_path)

# Plot accuracy
plt.plot(df['round'], df['accuracy'], marker='o')
plt.xlabel("Federated Round")
plt.ylabel("Global Accuracy")
plt.title("Federated Learning Accuracy Over Rounds")
plt.grid(True)

# Save plot
plot_path = os.path.join("..", "results", "federated_accuracy_plot.png")
plt.savefig(plot_path)
plt.show()
