from src.inferencer import infer
from src.config import load_config

if __name__ == '__main__':
    config = load_config()
    prompt = "YOUR_PROMPT_HERE"
    result = infer(model_path=config['save_dir'], prompt=prompt)
    print(result)
