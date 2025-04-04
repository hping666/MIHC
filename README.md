# MIHC: Multi-View Interpretable Hypergraph Neural Networks with Information Bottleneck for Chip Congestion Prediction

## Overview

MIHC is a deep learning framework designed for chip congestion prediction that:
1. Processes both netlist (topological) and layout (geometric) information using hypergraph neural networks
2. Incorporates an interpretable subgraph extraction mechanism based on Information Bottleneck
3. Fuses information from multiple views through a specially designed message-passing mechanism

The model can simultaneously predict congestion at both cell-level and grid-level, outperforming previous state-of-the-art methods.

## Repository Structure

```
MIHC/
├── configs/               # Configuration files
│   └── config.yaml        # Main configuration file
├── data/                  # Data processing modules
│   ├── __init__.py
│   ├── dataset.py         # Dataset class implementation
│   └── preprocessing.py   # Data preprocessing utilities
├── models/                # Model implementation
│   ├── __init__.py
│   ├── mihc.py            # Main MIHC model
│   ├── process.py         # Process module implementation
│   ├── interpretable.py   # Interpretable Subgraph module
│   ├── multi_view.py      # Multi-View HGNN module
│   └── prediction.py      # Prediction module
├── utils/                 # Utility functions
│   ├── __init__.py
│   ├── evaluation.py      # Evaluation metrics
│   └── visualization.py   # Visualization utilities
├── train.py               # Training script
├── test.py                # Testing script
└── requirements.txt       # Package dependencies
```

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/MIHC.git
cd MIHC

# Create and activate a virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Training

```bash
python train.py --config configs/config.yaml
```

### Testing

```bash
python test.py --config configs/config.yaml --checkpoint path/to/checkpoint.pth
```

### Configuration

Adjust the parameters in `configs/config.yaml` to customize:
- Model architecture (hidden dimensions, number of layers, etc.)
- Training parameters (learning rate, batch size, etc.)
- Dataset settings

