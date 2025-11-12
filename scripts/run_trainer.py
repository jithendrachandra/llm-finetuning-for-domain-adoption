from src.model_trainer import train_model
from src.config import load_config

if __name__ == '__main__':
    config = load_config()
    train_model(
        model_name=config['model_name'],
        processed_data_path=config['data']['processed_data_path'],
        config=config
    )
