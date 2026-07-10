"""載入 config.yaml 與 .env"""
import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")

with open(PROJECT_ROOT / "config.yaml", encoding="utf-8") as f:
    CONFIG = yaml.safe_load(f)

FINMIND_TOKEN = os.getenv("FINMIND_TOKEN", "")
DB_PATH = PROJECT_ROOT / CONFIG["data"]["db_path"]
DB_PATH.parent.mkdir(parents=True, exist_ok=True)
