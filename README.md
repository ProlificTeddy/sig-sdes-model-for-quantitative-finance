# Sig-SDEs Model for Quantitative Finance

[![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/downloads/) 
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2006.00218v2-b31b1b)](https://arxiv.org/pdf/2006.00218v2)

---

## Overview

This repository contains an implementation of the **Sig-SDEs model** as described in the research paper: [Sig-SDEs model for quantitative finance](https://arxiv.org/pdf/2006.00218v2) by *Imanol Perez Arribas, Cristopher Salvi, and Lukasz Szpruch*. 

The Sig-SDE framework introduces a novel, data-driven approach to model selection in quantitative finance by combining stochastic analysis, signature transforms, and generative modeling. It provides a robust methodology for calibrating models under both the risk-neutral measure ($\mathbb{Q}$) and the real-world measure ($\mathbb{P}$). This framework is particularly well-suited for pricing exotic financial derivatives and simulating realistic market scenarios for risk management and hedging strategies.

Key highlights of the Sig-SDE model include:
- **Signature Transform**: A powerful path-transform from stochastic analysis used for learning time-series data.
- **Neural SDEs**: A novel perspective on neural stochastic differential equations.
- **Dual Calibration**: Consistent calibration under both $\mathbb{Q}$ (pricing measure) and $\mathbb{P}$ (real-world measure).
- **Theoretical Guarantees**: Under certain conditions, the model ensures convergence of the proposed algorithms.

This repository provides a Python implementation of the Sig-SDE model, enabling users to experiment with the methodology and apply it to real-world financial data.

---

## How it Works

The Sig-SDE model leverages the **signature transform**, a mathematical tool from rough path theory, to encode the pathwise structure of time-series data. This encoding is then used to parameterize a stochastic differential equation (SDE) in a data-driven manner. Here's a high-level breakdown of the workflow:

1. **Signature Transform**:
   - The signature transform maps a continuous path (e.g., a time-series of asset prices) into a feature space that captures the path's essential geometric properties.
   - These features are used to parameterize the dynamics of the SDE.

2. **Stochastic Differential Equation (SDE)**:
   - The model defines an SDE where the drift and diffusion terms are parameterized by neural networks trained on historical data.
   - This allows the SDE to adapt to the underlying data distribution.

3. **Dual Calibration**:
   - The model is calibrated under both the risk-neutral measure ($\mathbb{Q}$) for pricing and the real-world measure ($\mathbb{P}$) for scenario generation.
   - This ensures consistency between pricing and risk management applications.

4. **Simulation and Applications**:
   - Once calibrated, the Sig-SDE model can simulate future market scenarios, compute risk profiles, and price exotic derivatives that depend on the entire trajectory of asset prices.

---

## Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/your-username/sig-sde-quant-finance.git
   cd sig-sde-quant-finance
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## Usage

The main implementation of the Sig-SDE model is provided in the `implementation.py` script. Here's how you can use it:

### 1. Data Preparation
Prepare your time-series data (e.g., historical asset prices) in a CSV file. The data should have the following format:
```
date,price
2023-01-01,100.0
2023-01-02,101.5
2023-01-03,102.3
...
```

### 2. Running the Script
Run the `implementation.py` script with the following command:
```bash
python implementation.py --data_path <path_to_your_data.csv> --output_path <path_to_save_results> --epochs <num_epochs> --batch_size <batch_size> --learning_rate <learning_rate>
```

#### Arguments:
- `--data_path`: Path to the input CSV file containing time-series data.
- `--output_path`: Directory where the results (e.g., calibrated model, simulations) will be saved.
- `--epochs`: Number of training epochs (default: 100).
- `--batch_size`: Batch size for training (default: 32).
- `--learning_rate`: Learning rate for the optimizer (default: 0.001).

### 3. Example
```bash
python implementation.py --data_path data/asset_prices.csv --output_path results/ --epochs 200 --batch_size 64 --learning_rate 0.0005
```

### 4. Outputs
After running the script, the following outputs will be generated in the specified `output_path`:
- **Calibrated Model**: The trained Sig-SDE model saved as a PyTorch checkpoint.
- **Simulated Scenarios**: A CSV file containing simulated future market scenarios.
- **Plots**: Visualizations of the calibration results and simulations.

---

## Dependencies

This implementation requires the following Python libraries:
- `numpy`
- `pandas`
- `torch`
- `scikit-learn`
- `matplotlib`
- `esig` (for signature transforms)

Install all dependencies using the provided `requirements.txt` file:
```bash
pip install -r requirements.txt
```

---

## Repository Structure

```
sig-sde-quant-finance/
│
├── data/                   # Example datasets for testing
├── results/                # Directory for saving outputs
├── implementation.py       # Main implementation of the Sig-SDE model
├── requirements.txt        # List of required Python libraries
├── LICENSE                 # License information
└── README.md               # Project documentation
```

---

## Citation

If you use this code in your research, please cite the original paper:

```
@article{perez2020sig,
  title={Sig-SDEs model for quantitative finance},
  author={Perez Arribas, Imanol and Salvi, Cristopher and Szpruch, Lukasz},
  journal={arXiv preprint arXiv:2006.00218},
  year={2020}
}
```

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## Acknowledgments

We would like to thank the authors of the paper, *Imanol Perez Arribas, Cristopher Salvi, and Lukasz Szpruch*, for their groundbreaking work on the Sig-SDE model. This repository is an independent implementation inspired by their research.

For more details, please refer to the original paper: [Sig-SDEs model for quantitative finance](https://arxiv.org/pdf/2006.00218v2).