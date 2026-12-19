import numpy as np

def compute_cross_entropy_loss(predicted_probs: np.ndarray, true_labels: np.ndarray, epsilon = 1e-15) -> float:
    # Your code here
    probs = np.clip(predicted_probs, epsilon, 1- epsilon)
    L = -np.sum(true_labels * np.log(probs), axis = 1)
    return float(np.mean(L))