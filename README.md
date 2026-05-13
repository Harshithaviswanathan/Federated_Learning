# FedSam: Privacy-Preserving Federated Learning with Data Heterogeneity Mitigation

A PyTorch implementation of **FedSam**, a federated learning framework that combines Differential Privacy (DP-SGD), cluster-based client sampling, memory-based aggregation, and synthetic virtual datasets to improve federated learning performance under highly Non-IID settings.

---

# 📌 Overview

Federated Learning (FL) enables decentralized model training without directly sharing user data. However, real-world FL systems face two major challenges:

* Privacy leakage
* Data heterogeneity (Non-IID client data)

FedSam addresses both issues using:

* Differentially Private SGD (DP-SGD)
* Cluster-based client selection
* Memory mechanism aggregation
* Synthetic virtual datasets for privacy-safe fingerprinting

This project evaluates FedSam on:

* MNIST
* Fashion-MNIST
* MedicalMNIST

---

# 🏗️ Architecture

```text
                ┌─────────────────────┐
                │   Task Publisher    │
                │  Builds Virtual Dv  │
                └─────────┬───────────┘
                          │
                          ▼
                ┌─────────────────────┐
                │       Server        │
                │ ------------------  │
                │ 1. Merge Clients    │
                │ 2. Send Global Wg   │
                │ 3. Aggregate Models │
                │ 4. Cluster Sampling │
                └─────────┬───────────┘
                          │
          ┌───────────────┼───────────────┐
          ▼                               ▼
   ┌────────────┐                 ┌────────────┐
   │  Client 1  │                 │  Client N  │
   │ DP-SGD     │                 │ DP-SGD     │
   │ Local Train│                 │ Local Train│
   └────────────┘                 └────────────┘
```

---

# ✨ Features

* Differential Privacy using DP-SGD
* Non-IID federated client distribution
* KMeans-based cluster sampling
* Memory mechanism aggregation
* Synthetic virtual dataset generation
* Support for grayscale and RGB datasets
* Automatic image shape/class detection
* Warmup scheduling for better convergence
* Automatic model checkpoint saving

---

# 📂 Supported Datasets

| Dataset       | Type               | Channels | Classes |
| ------------- | ------------------ | -------- | ------- |
| MNIST         | Handwritten digits | 1        | 10      |
| Fashion-MNIST | Fashion images     | 1        | 10      |
| MedicalMNIST  | Medical scans      | 3        | 6       |

---

# ⚙️ Installation

## 1. Clone Repository

```bash
git clone https://github.com/your-username/fedsam.git
cd fedsam
```

---

## 2. Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

#### Windows

```bash
venv\Scripts\activate
```

#### Linux / Mac

```bash
source venv/bin/activate
```

---

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

Or manually:

```bash
pip install torch torchvision opacus scikit-learn scipy matplotlib kagglehub
```

---

#r requirements.txt

````

Or manually:

```bash
pip install torch torchvision opacus scikit-learn scipy matplotlib kagglehub
````

---

# 📦 Requirements

```txt
torch
torchvision
numpy
scipy
scikit-learn
matplotlib
opacus
kagglehub
```

---

# 🚀 Running the Project

## MNIST Training

```bash
python fedsam_mnist.py
```

---

## Fashion-MNIST Training

```bash
python fedsam_fashionmnist.py
```

---

## MedicalMNIST Training

```bash
python fedsam_medicalmnist.py
```

---

# 🧠 Core Concepts

## 1. Non-IID Client Distribution

Clients receive data shards containing at most 2 label classes, simulating realistic federated environments.

```python
create_non_iid_clients(dataset, num_clients=100)
```

---

## 2. Differential Privacy (DP-SGD)

Each client trains locally using:

* Gradient clipping
* Gaussian noise injection
* Privacy accounting

Implemented using:

```python
PrivacyEngine.make_private_with_epsilon()
```

---

## 3. Virtual Dataset (Dv)

A synthetic dataset is generated using:

* Per-class pixel means
* Per-class standard deviations
* Gaussian sampling

Purpose:

* Client fingerprinting
* Cluster sampling
* Privacy-safe evaluation

Real client data is never shared.

---

## 4. Memory Aggregation

FedSam uses the following memory mechanism:

```math
w_g^{t+1} = (1-\alpha)w_g^t + \alpha \sum_m p_m w_m^{t+1}
```

Where:

* (w_g^t) → previous global model
* (w_m^{t+1}) → local client models
* (p_m) → client contribution weight
* (\alpha) → memory coefficient

---

## 5. Cluster Sampling

Clients are clustered using:

* KMeans clustering
* Per-class accuracy fingerprints

Representative clients are selected from each cluster to improve diversity and reduce bias.

---

# 🔥 Training Pipeline

Each communication round consists of:

1. Random client selection
2. Warmup client inclusion
3. Local DP-SGD training
4. Client fingerprint generation
5. Memory-based aggregation
6. Cluster sampling
7. Global evaluation

---

# 📈 Visualization

The project includes:

* Prediction visualization
* Correct/incorrect color coding
* Accuracy evaluation plots

---

# 🧪 Experimental Settings

| Parameter     | Value |
| ------------- | ----- |
| Clients       | 100   |
| Rounds        | 100   |
| Local Epochs  | 2     |
| Learning Rate | 0.1   |
| LR Decay      | 0.995 |
| Batch Size    | 32    |
| Clusters      | 5     |
| Alpha         | 0.3   |

---

# 📁 Saved Models

Models are automatically saved:

```text
fedsam_mnist.pth
fedsam_fashionmnist.pth
fedsam_medicalmnist.pth
```



# 📌 Future Improvements

* Federated Transformer models
* Adaptive privacy budgets
* Secure aggregation
* Personalized federated learning
* Communica Flower/FedML integration
* GPU multi-node training

```
```
