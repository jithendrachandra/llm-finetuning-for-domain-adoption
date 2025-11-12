from src.data_preprocessing import preprocess_data
from src.config import load_config

if __name__ == '__main__':
    config = load_config()
    preprocess_data(
        raw_data_path=config['data']['raw_data_path'],
        processed_data_path=config['data']['processed_data_path'],
        prompt_template=config['data'].get('prompt_template')
    )
