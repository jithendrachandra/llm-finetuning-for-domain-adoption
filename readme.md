# LLM Fine Tuning for Domain Expansion

This project provides a modular pipeline for fine-tuning large language models (LLMs) for domain expansion. 
Customize for any domain/task by updating data and configs.

### Pipeline
1. Data Preprocessing
2. Model Fine-tuning
3. Inference / Prediction
4. Evaluation

### Usage

Install dependencies:
    pip install -r requirements.txt

Modify `config.yaml` for your custom model and data.

Run each stage:
    python scripts/run_preprocessing.py
    python scripts/run_trainer.py
    python scripts/run_inference.py
    python scripts/run_evaluation.py
