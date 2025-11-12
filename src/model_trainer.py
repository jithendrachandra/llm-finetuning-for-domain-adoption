from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from datasets import load_dataset, Dataset
import torch
import json

def load_data(processed_data_path):
    with open(processed_data_path, 'r') as f:
        data = json.load(f)
    return Dataset.from_list(data)

def train_model(model_name, processed_data_path, config):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    data = load_data(processed_data_path)

    def tokenize(batch):
        return tokenizer(batch['prompt'], truncation=True, padding='max_length', max_length=256)

    tokenized = data.map(tokenize, batched=True)

    args = TrainingArguments(
        output_dir=config['save_dir'],
        num_train_epochs=config['num_train_epochs'],
        per_device_train_batch_size=config['train_batch_size'],
        save_steps=500,
        save_total_limit=2,
        logging_steps=config['log_steps'],
        learning_rate=config['learning_rate']
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )
    trainer.train()
    trainer.save_model(config['save_dir'])
    print("Model fine-tuned and saved.")

