import json

def preprocess_data(raw_data_path, processed_data_path, prompt_template=None):
    with open(raw_data_path, 'r') as f:
        raw_data = json.load(f)
    processed = []
    for sample in raw_data:
        prompt = sample['prompt']
        response = sample['response']
        # Optionally, modify prompts for few-shot/domain adaptation here
        if prompt_template:
            with open(prompt_template, 'r') as pt:
                prompt = pt.read().format(**sample)
        processed.append({'prompt': prompt, 'response': response})
    with open(processed_data_path, 'w') as f:
        json.dump(processed, f)
    print(f"Processed data saved to {processed_data_path}")
