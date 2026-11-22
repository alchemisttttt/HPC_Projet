from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]      # the project folder
CONFIG_PATH = ROOT / "config" / "datasets.yaml"


def load_config():
    with open(CONFIG_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)