# Meme Sentiment Classification

Multi-modal deep learning project for meme sentiment classification using:
- Image features (ResNet18)
- Text features (BERT)

## Project Structure
- `preprocessing.ipynb`: Data preprocessing
- `feature_extraction.ipynb`: Feature extraction using ResNet18 and BERT
- `memotion_dataset_7k/`: Dataset folder

## Setup
```bash
pip install -r requirements.txt
```

## Feature Extraction
- Image features: 512-dimensional vectors from ResNet18
- Text features: 768-dimensional vectors from BERT