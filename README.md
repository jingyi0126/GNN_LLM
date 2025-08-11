# GNN-LLM Fusion Model for Activity Prediction

This project implements a Graph Neural Network (GNN) and Large Language Model (LLM) fusion approach for activity prediction in business process mining.

## Overview

The model combines:
- **Time-Aware Graph Attention Networks (TimeAwareGAT)** for capturing activity relationships and temporal patterns
- **DistilBERT** for natural language processing of activity descriptions
- **Fusion mechanism** to integrate graph-based and text-based representations

## Features

- Multi-dataset support (BPIC2017, BPIC2020, BPIC2012, Helpdesk, Sepsis)
- Integrated training and evaluation pipeline
- TensorBoard logging for experiment tracking
- Comprehensive metrics (F1-score, Precision, Recall)
- Multi-language text processing (English, Dutch)

## Project Structure

```
├── train_predict.py      # Main training and evaluation script
├── models/              # Model implementations
│   ├── fusion_model.py  # Main fusion model
│   ├── gnn_encoder.py   # Graph neural network encoder
│   └── llm_predictor.py # Language model predictor
├── myutils/             # Utility functions
│   ├── build_graph.py   # Graph construction
│   ├── dataset.py       # Dataset handling
│   ├── text_processing.py # Text preprocessing
│   └── config_loader.py # Configuration management
├── configs/             # Dataset-specific configurations
└── notebooks/           # Jupyter notebooks for analysis
```

## Requirements

- Python 3.8+
- PyTorch
- PyTorch Geometric
- Transformers
- NetworkX
- pandas
- numpy
- scikit-learn
- TensorBoard

## Usage

1. Configure your dataset in the `configs/` directory
2. Run training and evaluation:
   ```bash
   python train_predict.py --config configs/your_dataset.yaml
   ```

## Datasets

The model supports several business process datasets:
- **BPIC2017**: Application process dataset
- **BPIC2020**: Travel permit data
- **BPIC2012**: Application process
- **Helpdesk**: IT service management
- **Sepsis**: Medical process data

## Model Architecture

The fusion model integrates:
1. **Graph Construction**: Activities and their relationships are modeled as a temporal graph
2. **GNN Encoding**: TimeAwareGAT processes the activity graph to capture structural patterns
3. **Text Processing**: DistilBERT encodes activity descriptions and context
4. **Fusion Layer**: Combines graph and text representations for final prediction

## Results

The model achieves competitive performance across multiple datasets, with particularly strong results on:
- Activity prediction accuracy
- Next activity recommendation
- Process outcome prediction

## Contributing

Feel free to submit issues and enhancement requests!

## License

This project is licensed under the MIT License.
