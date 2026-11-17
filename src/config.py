"""Define project paths, model names, and runtime configuration."""

import os
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parent.parent))
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_ROOT / "data"))
IMAGES_DIR = Path(os.getenv("IMAGES_DIR", DATA_DIR / "images"))
EMBEDDINGS_DIR = Path(os.getenv("EMBEDDINGS_DIR", DATA_DIR / "embeddings"))
MODELS_DIR = Path(os.getenv("MODELS_DIR", PROJECT_ROOT / "models"))
RESULTS_DIR = Path(os.getenv("RESULTS_DIR", PROJECT_ROOT / "results"))
TEST_DATASET_PATH = Path(
    os.getenv(
        "TEST_DATASET_PATH",
        DATA_DIR / "evaluation" / "evaluation_dataset.csv",
    )
)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5vl")
LLM_API_URL = os.getenv(
    "LLM_API_URL",
    "http://host.docker.internal:11434/v1/chat/completions",
)
LLM_API_KEY = os.getenv("LLM_API_KEY") or None
LLM_API_TIMEOUT = float(os.getenv("LLM_API_TIMEOUT", "600"))

MODEL_COLPALI_NAME = "TomoroAI/tomoro-colqwen3-embed-4b"
# MODEL_COLPALI_NAME = "vidore/colqwen2.5-v0.2"

def embedding_file(model_name=MODEL_COLPALI_NAME):
    filename = f"colpali_embedding_{model_name.replace('/', '_')}.pt"
    return EMBEDDINGS_DIR / filename


def result_file(prefix, suffix="csv"):
    return RESULTS_DIR / f"{prefix}.{suffix}"