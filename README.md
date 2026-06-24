# KR-GT V18: Gene Regulatory Network Inference & Murburn Aging Pipeline

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-lightgrey.svg)]()

**KR-GT (Knowledge-Retrieval Augmented Graph Transformer)** is an advanced bioinformatics pipeline designed to infer **Gene Regulatory Networks (GRNs)** from single-cell RNA sequencing (scRNA-seq) data, simulate metabolic aging using the **Murburn ROS Dynamics model**, and perform deep topological network analysis.

The system uses a **weighted ensemble classifier** (Deep Neural Network + Random Forest + Gradient Boosting) to achieve high-confidence edge prediction, benchmarked against the gold-standard ChIP-seq ground truths.

---

## 🚀 Key Features

* **Ensemble GRN Inference**: Soft voting ensemble combining PyTorch-based Deep Neural Networks, Random Forest, and Gradient Boosting.
* **Murburn Aging Simulation**: Simulates the effects of Reactive Oxygen Species (ROS) accumulation on gene promoter accessibility over time using sigmoidal decay.
* **Topological & Modularity Clustering**: Modularity clustering (greedy modularity community detection) and calculation of network centralities (PageRank, Betweenness, Closeness, K-Core).
* **Automated Evolutionary Visualizations**: Generates 50 high-resolution publication-quality network graphs and plots.
* **Dynamic PDF Reporting**: Compiles comprehensive and final project reports with embedded figures and tables using ReportLab.

---

## 📂 Repository Structure

```
kr-gt-grn-murburn-aging/
├── archive/                     # Standalone historical scripts and original notebooks
├── configs/                     # Configuration parameters
│   └── config.yaml              # Directory paths, training params, and aging thresholds
├── src/                         # Modular package source code
│   ├── __init__.py              # Package marker
│   ├── data_loader.py           # Ingestion, name-pattern based resolution, and zip handling
│   ├── preprocessing.py         # Scaling, transposition, and edge feature engineering
│   ├── models.py                # PyTorch DNN, RF, and GB models
│   ├── training.py              # Early stopping training loop and ensemble evaluation
│   ├── murburn_aging.py         # Murburn role analysis & senescence simulation
│   ├── phylogeny_analysis.py    # modulatory community detection and topologies
│   ├── visualization.py         # ML, Murburn, and 50 evolutionary plot routines
│   └── report_generator.py      # PDF report build orchestrations
├── main.py                      # Unified pipeline entry point orchestrator
├── requirements.txt             # Project library dependencies
├── setup.sh                     # Unix environment setup script
├── LICENSE                      # MIT Open Source License
└── CONTRIBUTING.md              # Project contribution guidelines
```

---

## 🛠️ Prerequisites & Setup

Ensure you have **Python 3.10+** installed on your system.

### 1. Clone the Repository
```bash
git clone https://github.com/Runtime-Slayers/kr-gt-grn-murburn-aging.git
cd kr-gt-grn-murburn-aging
```

### 2. Create and Activate Virtual Environment
* **Windows**:
  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  ```
* **Linux / macOS**:
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

---

## 🏃 Running the Pipeline

You can run the entire pipeline end-to-end or run specific stages individually using the `main.py` entry point.

### Run All Stages Sequentially
```bash
python main.py --all
```

### Run a Specific Stage
```bash
# Data loading and extraction
python main.py --stage data

# Machine learning training and ensemble inference
python main.py --stage ml

# Murburn ROS aging simulation
python main.py --stage murburn

# Evolutionary analysis and 50 plots generation
python main.py --stage evolution

# Compilation of PDF Reports
python main.py --stage report
```

---

## 📊 Pipeline Architecture

```
                       ┌───────────────────────────────┐
                       │        1. RAW DATASETS        │
                       │ (expression, edges, geneinfo) │
                       └───────────────┬───────────────┘
                                       │
                                       ▼
                       ┌───────────────────────────────┐
                       │      2. PREPROCESSING &       │
                       │      FEATURE ENGINEERING      │
                       └───────────────┬───────────────┘
                                       │
                                       ▼
                       ┌───────────────────────────────┐
                       │      3. ENSEMBLE CLASSIFIER   │
                       │    (DNN + RF + GB Voting)     │
                       └───────────────┬───────────────┘
                                       │
                                       ▼
                       ┌───────────────────────────────┐
                       │     4. MURBURN ROS SIMULATION │
                       │    (Aging & Role Analysis)    │
                       └───────────────┬───────────────┘
                                       │
                                       ▼
                       ┌───────────────────────────────┐
                       │     5. EVOLUTIONARY GRN       │
                       │    (Centralities & Plots)     │
                       └───────────────┬───────────────┘
                                       │
                                       ▼
                       ┌───────────────────────────────┐
                       │    6. PDF REPORT GENERATOR    │
                       │  (Complete & Final Reports)   │
                       └───────────────────────────────┘
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🤝 Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.
