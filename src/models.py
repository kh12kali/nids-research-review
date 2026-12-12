"""
Model Architectures for Network Intrusion Detection
Includes:
1. Low-Latency MLP (A-NIDS baseline)
2. Graph Neural Network Module (ResACAG / TCG-IDS concept)
3. LLM Explanation Handler (XG-NID explainability concept)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LowLatencyNIDS(nn.Module):
    """Shallow Neural Network designed for microsecond-level detection latency."""
    def __init__(self, input_dim: int, num_classes: int):
        super(LowLatencyNIDS, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.out = nn.Linear(32, num_classes)

    def forward(self, x):
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.fc2(x))
        return self.out(x)


class GraphNIDSModule(nn.Module):
    """Representation of Graph-based NIDS feature extraction."""
    def __init__(self, in_features: int, hidden_dim: int, num_classes: int):
        super(GraphNIDSModule, self).__init__()
        self.fc_in = nn.Linear(in_features, hidden_dim)
        self.residual_layer = nn.Linear(hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        h = F.relu(self.fc_in(x))
        # Residual connection to preserve topological feature context
        h = h + F.relu(self.residual_layer(h))
        return self.classifier(h)


class LLMExplanationHandler:
    """Formats NIDS detection outputs into prompts for LLM remediation (XG-NID concept)."""
    @staticmethod
    def generate_explanation_prompt(attack_type: str, confidence: float, source_ip: str) -> str:
        prompt = (
            f"ALERT: Network Intrusion Detected!\n"
            f"Type: {attack_type}\n"
            f"Confidence: {confidence * 100:.2f}%\n"
            f"Source IP: {source_ip}\n\n"
            f"Please explain the mechanism of this attack in plain English and "
            f"provide immediate Standard Operating Procedure (SOP) steps to block it."
        )
        return prompt
