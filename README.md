# Advanced Network Intrusion Detection Systems (NIDS): Comparative Analysis & Implementation Framework

## Executive Summary
This repository presents a comparative study and lightweight implementation framework based on four state-of-the-art Network Intrusion Detection System (NIDS) research papers. The project analyzes key challenges in modern network security—including **data drift**, **computational complexity in Graph Neural Networks (GNNs)**, **explainability in AI models**, and **temporal dynamic modeling**—and provides Python implementations representing their core architectures.

---

## 1. Literature Review & Core Paper Analysis

### 1. A-NIDS: Adaptive NIDS via Clustering and Stacked CTGAN
* **Core Problem:** Traditional deep learning models suffer from **data drift** as network traffic evolves over time, leading to performance degradation and catastrophic forgetting during model updates [5, 6].
* **Methodology:** Implements a shallow fully-connected network as the main detection module to ensure microsecond-level latency [1, 7]. It utilizes an **unsupervised clustering model** for data drift detection and a **Stacked CTGAN** to generate historical traffic samples for retraining without incurring high data storage costs [8, 9].
* **Key Results:** Achieves a detection latency as low as **5 μs** with robust performance across CICIDS-2017 and CSE-CICIDS-2018 datasets [1, 10].

### 2. ResACAG: Residual Adaptive Context-Aware Graph Neural Network
* **Core Problem:** GNNs introduce significant computational overhead and memory consumption when scaling to large network graph topologies [11, 12].
* **Methodology:** Maps IP addresses and ports to bipartite graph nodes and traffic flows to edges [13]. Introduces **edge-based adaptive sampling** to dynamically allocate computational resources, a **gated multi-scale feature fusion**, a **context broadcasting mechanism (CB)** for global node interaction, and **residual connections** to prevent edge feature dilution [14-17].
* **Key Results:** Achieves **89.81% to 96.46% F1 Weighted scores** across public benchmarks while significantly reducing GNN memory overhead [18, 19].

### 3. XG-NID: Dual-Modality HGNN with LLM Explainability
* **Core Problem:** Deep learning NIDS operate as "black boxes" and fail to integrate flow-level and packet-payload-level data modalities simultaneously for real-time inference [20-22].
* **Methodology:** Fuses flow-level and packet payload features into a **Heterogeneous Graph Neural Network (HGNN)** using graph-level classification for real-time inference [3, 23, 24]. Combines **Integrated Gradients** with Large Language Models (LLMs) (e.g., Llama 3-8B) via zero-shot prompts to produce plain-English threat summaries and actionable Standard Operating Procedures (SOPs) [25-27].
* **Key Results:** Delivers a **97% F1 multi-class classification score** with an average HGNN inference latency of **6.56 ms** per sample [3, 28].

### 4. TCG-IDS: Self-Supervised Temporal Contrastive Graph Learning
* **Core Problem:** Heavy reliance on massive manually-labeled datasets to detect dynamic attacks in Zero Trust next-generation networks [4, 29, 30].
* **Methodology:** Models traffic as continuous dynamic graphs and introduces three self-supervised contrastive learning objectives: **temporal contrasting** (tracking time dependencies), **asymmetric contrasting** (predicting neighbor embeddings), and **masked contrasting** (learning multi-facet node attributes from partial data) [31-34].
* **Key Results:** Reaches a balanced accuracy of **99.48%** on NF-CSE-CIC-IDS2018-V2 with a low mean false positive rate (mFPR) of **3.34%** without requiring extensive labeled training samples [4, 35].

---

## 2. Comparative Matrix

| Paper / Model | Primary Architecture | Core Innovation | Key Performance Metric | Target Security Gap |
| :--- | :--- | :--- | :--- | :--- |
| **A-NIDS** | Shallow MLP + Stacked CTGAN | Bypass clustering & GAN retraining | 5 μs detection latency | Data drift & catastrophic forgetting |
| **ResACAG** | Bipartite E-GraphSAGE | Adaptive edge sampling & residual fusion | 96.46% F1 Weighted | GNN memory overhead & over-smoothing |
| **XG-NID** | Dual-Modality HGNN + LLM | Multi-modal fusion & LLM explainability | 97% F1 score & 6.56 ms inference | "Black box" AI & payload exploit defense |
| **TCG-IDS** | Self-Supervised Temporal GNN | Triple contrastive loss objectives | 99.48% Balanced Accuracy | Reliance on manually-labeled datasets |

---

## 3. Repository Architecture & Code Overview

This repository includes modular Python implementations matching the paradigms described in the literature:

```text
nids-research-review/
├── README.md                 # Project summary & literature analysis
├── requirements.txt          # PyTorch, PyG, and Scikit-Learn dependencies
└── src/
    ├── data_preprocessing.py # Preprocessing pipeline (cleaning NaNs/Infs, scaling, encoding)
    ├── models.py             # Architectures: LowLatencyNIDS (MLP), GraphNIDSModule, LLMExplanationHandler
    └── train_eval.py         # Benchmarking suite (Accuracy, F1-Score, Latency in µs)
