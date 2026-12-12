"""
Training and Evaluation Suite for NIDS Benchmarking
Calculates classification metrics (Accuracy, F1-Score) and measures inference latency.
"""

import time
import torch
import numpy as np
from sklearn.metrics import classification_report, f1_score, accuracy_score
from models import LowLatencyNIDS, LLMExplanationHandler


def evaluate_model_performance(model, X_test_tensor, y_test_tensor):
    """Evaluates accuracy, F1-score, and average inference latency per sample."""
    model.eval()
    
    # Measure latency in microseconds
    start_time = time.perf_counter()
    with torch.no_grad():
        outputs = model(X_test_tensor)
        predictions = torch.argmax(outputs, dim=1)
    end_time = time.perf_counter()

    total_time_us = (end_time - start_time) * 1e6
    avg_latency_us = total_time_us / len(X_test_tensor)

    acc = accuracy_score(y_test_tensor.numpy(), predictions.numpy())
    f1 = f1_score(y_test_tensor.numpy(), predictions.numpy(), average='weighted')

    print("--- Performance Evaluation ---")
    print(f"Accuracy: {acc * 100:.2f}%")
    print(f"F1-Score: {f1 * 100:.2f}%")
    print(f"Average Latency: {avg_latency_us:.2f} µs per flow")
    
    return acc, f1, avg_latency_us


if __name__ == "__main__":
    # Dummy test to verify evaluation logic
    input_dim = 20
    num_classes = 2
    samples = 1000

    dummy_input = torch.randn(samples, input_dim)
    dummy_labels = torch.randint(0, num_classes, (samples,))

    model = LowLatencyNIDS(input_dim=input_dim, num_classes=num_classes)
    evaluate_model_performance(model, dummy_input, dummy_labels)
    
    # Demonstrate LLM Prompt generation
    prompt = LLMExplanationHandler.generate_explanation_prompt("DDoS-SYN-Flood", 0.985, "192.168.1.105")
    print("\n--- Sample LLM Prompt ---")
    print(prompt)
