# TSK Fuzzy System for Asphalt Performance Prediction

A first-order **Takagi–Sugeno–Kang (TSK)** fuzzy modeling pipeline in Python to predict mechanical and performance properties of asphalt mixtures from binder, volumetric, and aggregate gradation parameters.

Developed for the **Fuzzy Sets and Systems** course (Project 2) by **Alireza Salahi**.

---

## Overview

Rather than fitting a single multi-output regressor, this project trains **four independent first-order TSK fuzzy systems**—one per target property—sharing a unified preprocessing, feature-engineering, and feature-selection pipeline:

1. **Data Loading & Cleaning**: Resolves raw column headers robustly via alias matching, coerces fields to numeric types, and removes invalid rows.
2. **Feature Engineering & Selection**: Computes two domain-inspired engineered features (`binder_to_air_void_ratio` and `gradation_balance`) and selects the top 10 features ranked by average absolute Pearson correlation across all four targets on the training split.
3. **Antecedent Fuzzy Set Generation**: Applies **Fuzzy C-Means (FCM)** clustering (`m = 2.0`) on standardized training features; each cluster defines a fuzzy rule with per-feature Gaussian membership functions whose widths ($\sigma$) come from membership-weighted variance.
4. **Consequent Parameter Tuning**: Estimates each rule's local linear equation coefficients via closed-form **ridge-regularized least squares** ($\alpha = 10^{-3}$).
5. **Evaluation & Inference**: Evaluates train/test RMSE on an 80/20 random split (`seed = 42`) and provides both a CLI script and an interactive `ipywidgets` notebook UI for single-sample mix predictions.

---

## Dataset

The cleaned dataset in [`datasets/asphalt-dataset.csv`](datasets/asphalt-dataset.csv) (derived from [`datasets/Asphalt-Dataset-ToClass.xlsx`](datasets/Asphalt-Dataset-ToClass.xlsx)) contains **168 asphalt mix samples** across **10 base input features** and **4 target outputs**. Full variable definitions are available in [`docs/Prj2-dataset-description.pdf`](docs/Prj2-dataset-description.pdf).

### Input Features (10 Base Inputs)

| Category | Feature | Description | Unit |
| :--- | :--- | :--- | :--- |
| Binder | `viscosity` | Binder resistance to flow ($\eta$) | Pa·s |
| Asphalt Content | `pb` | Total asphalt cement content by weight | % |
| Asphalt Content | `pbe` | Effective (unabsorbed) asphalt content | % |
| Volumetric | `gmm` | Maximum theoretical specific gravity | — |
| Volumetric | `unit_weight` | Bulk density of compacted asphalt mix | kg/m³ |
| Volumetric | `va` | Air voids in compacted mix | % |
| Gradation | `p200` | Material passing 0.075 mm sieve | % |
| Gradation | `p4` | Cumulative percent retained on 4.75 mm sieve | % |
| Gradation | `p38` | Cumulative percent retained on 9.5 mm sieve | % |
| Gradation | `p34` | Cumulative percent retained on 19 mm sieve | % |

**Engineered Features:**
- `binder_to_air_void_ratio = pbe / max(va, 1e-6)`
- `gradation_balance = (p4 + p38 + p34) - p200`

**Selected Top-10 Features (by mean $|\text{Pearson } r|$ on training data):**
`['p4', 'gradation_balance', 'p38', 'p200', 'viscosity', 'pb', 'pbe', 'p34', 'va', 'unit_weight']`

### Target Outputs (4 Properties)

| Output | Description | Unit |
| :--- | :--- | :--- |
| **Adjusted Stability** | Maximum Marshall load the specimen can withstand | kN |
| **Flow** | Plastic deformation at maximum load | mm |
| **ITSM-20°C** | Indirect Tensile Stiffness Modulus at 20°C | MPa |
| **ITSM-30°C** | Indirect Tensile Stiffness Modulus at 30°C | MPa |

---

## Results

Rule counts ($R \in \{2, 4, 6, 8, 10\}$) were evaluated to balance training accuracy against generalization (avoiding overfitting on the 80/20 split). The selected per-output configurations and corresponding RMSE results are:

| Output | Selected Rules | RMSE (Train) | RMSE (Test) |
| :--- | :---: | :---: | :---: |
| **Flow** (mm) | 6 | 0.6061 | 0.7928 |
| **Adjusted Stability** (kN) | 4 | 0.7822 | 1.0961 |
| **ITSM-20°C** (MPa) | 4 | 446.4119 | 479.7563 |
| **ITSM-30°C** (MPa) | 10 | 104.9708 | 148.0006 |

### Visualizations

![Actual vs Predicted](figures/Figure1_Actual_vs_Predicted.png)

![TSK Control Surfaces](figures/Figure2_TSK_Control_Surface.png)

---

## Project Structure

```text
.
├── datasets/
│   ├── asphalt-dataset.csv             # Cleaned dataset (168 samples x 14 columns)
│   └── Asphalt-Dataset-ToClass.xlsx    # Original course Excel dataset
├── docs/
│   ├── Prj2-dataset-description.pdf    # Assignment & dataset specification
│   ├── TSK_Project_Report.docx         # Full project report (Word)
│   └── TSK_Project_Report.pdf          # Full project report (PDF, includes Farsi summary)
├── figures/
│   ├── Figure1_Actual_vs_Predicted.png # Train/test actual vs. predicted scatter plots
│   └── Figure2_TSK_Control_Surface.png # 3D TSK control surfaces
├── notebooks/
│   └── TSK_Asphalt_Prediction.ipynb    # Full interactive notebook + ipywidgets UI
├── src/
│   ├── __init__.py
│   └── tsk_asphalt_system.py           # Standalone training, evaluation, and inference script
├── tests/
│   └── test_tsk_system.py              # Unit & integration tests
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Getting Started

### Prerequisites

- Python 3.9+

### Installation

```bash
git clone <your-repo-url>
cd <repo-folder>
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Usage

#### 1. Run the Python Script

Run training and evaluation with the tuned per-output rule counts (`datasets/asphalt-dataset.csv` is loaded automatically):

```bash
python src/tsk_asphalt_system.py
```

Include the full rule-count sweep (`2, 4, 6, 8, 10` rules) or specify a uniform rule count:

```bash
python src/tsk_asphalt_system.py --compare
python src/tsk_asphalt_system.py --rules 6
python src/tsk_asphalt_system.py --data path/to/custom.csv --test-size 0.2 --seed 42
```

#### 2. Run the Interactive Jupyter Notebook

```bash
jupyter lab notebooks/TSK_Asphalt_Prediction.ipynb
```

The notebook includes the complete rule sweep, sample IF–THEN TSK rules, scatter & 3D control surface plots, and an interactive `ipywidgets` form to predict all four outputs from custom mix inputs.

#### 3. Run Tests

```bash
pytest
```

---

## Documentation & Acknowledgment

- Full methodology, mathematical formulations, rule examples, result interpretation, and a Farsi summary are documented in [`docs/TSK_Project_Report.pdf`](docs/TSK_Project_Report.pdf).
- **Academic Honesty Note** (from Section 9 of the report): Coding assistance and minor report drafting sections were prepared with ChatGPT 5.3 Codex; analysis, reasoning, interpretation, and manual inferences were completed by the author.
