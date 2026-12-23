from dataclasses import asdict 
from pathlib import Path 
import json

post_init_keys = [
    'R_coil',
    'rho',
    'P_ram',
    'P_th',
    'B_ref',
    'n_floor',
]

def save_cfg_to_json(cfg, filepath: str) -> None:
    """Converts a dataclass instance to JSON and saves it to a file."""
    # Convert dataclass to a standard dictionary
    data_dict = asdict(cfg)
    filename = 'config_used.json'
    filepath = Path(filepath, filename)
    # Save the dictionary as a pretty-printed JSON file
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data_dict, f, indent=4)
    print(f"Successfully saved data to {filepath}")