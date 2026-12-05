"""Load shared physical configuration."""
import json
from pathlib import Path

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / 'shared' / 'material_config.json'

def load_config(path=DEFAULT_CONFIG):
    with Path(path).open(encoding='utf-8') as file:
        return json.load(file)
