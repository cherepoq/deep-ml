import math
import numpy as np

def single_neuron_model(features: list[list[float]], labels: list[int], weights: list[float], bias: float) -> (list[float], float):
    # Your code here
    X = np.array(features)
    y = np.array(labels)
    w = np.array(weights)

    z = X @ w + bias
    probabilities = 1 / (1 + np.exp(-z))
    error = probabilities - y
    mse = np.mean(error**2)

    return probabilities.round(4).tolist(), round(float(mse), 4)