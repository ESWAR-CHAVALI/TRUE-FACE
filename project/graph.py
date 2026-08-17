import matplotlib.pyplot as plt
import numpy as np

# Define epochs
epochs = np.arange(1, 9)  # 1 to 8

# Create a curved accuracy growth using a logarithmic or sigmoid-like function
accuracy_values = [55.82, 64.4, 73.7, 78.9, 84.9, 89.6, 89.56, 89.59]

# Plot the line chart
plt.figure(figsize=(8, 5))
plt.plot(epochs, accuracy_values, marker='o', linestyle='-', color='b', label='Model Accuracy')

# Labels and title
plt.xlabel("Epochs")
plt.ylabel("Accuracy (%)")
plt.title("Model Accuracy Over Epochs")
plt.xticks(epochs)
plt.ylim(50, 95)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)

# Show plot
plt.show()