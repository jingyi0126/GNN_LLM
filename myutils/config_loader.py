import yaml
import torch

def load_config(path='config.yaml'):
    with open(path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # Debug CUDA availability
    print(f"Is CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Number of available GPUs: {torch.cuda.device_count()}")
        print(f"Current GPU: {torch.cuda.get_device_name(0)}")
    
    # Use the device specified in the config (if CUDA is available)
    config['device'] = torch.device(config['device'] if torch.cuda.is_available() else 'cpu')
    print(f"Device set to: {config['device']}")
    
    return config

