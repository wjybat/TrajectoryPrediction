"""
Configuration for the Trajectory Prediction pipeline.
Set environment variables, create a .env file, or edit this file directly.
"""
import os
from pathlib import Path

# Load .env file if present (silently ignored if python-dotenv is not installed)
try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=Path(__file__).parent / ".env", override=False)
except ImportError:
    pass

# ── LLM API (OpenAI-compatible) ──────────────────────────────────────────────
LLM_API_BASE: str = os.getenv("LLM_API_BASE", "https://api.openai.com/v1")
LLM_API_KEY: str  = os.getenv("LLM_API_KEY",  "your-api-key-here")
LLM_MODEL: str    = os.getenv("LLM_MODEL",    "gpt-4o")

# ── Paths ─────────────────────────────────────────────────────────────────────
DATA_DIR:          str = "data/raw"
PROCESSED_DIR:     str = "data/processed"
HABIT_PROFILE_PATH: str = "data/processed/habit_profile.json"


def resolve_data_input_path(data_input: str | os.PathLike[str]) -> Path:
    """Resolve a dataset input that may be an absolute path, relative path, or raw subpath."""
    path = Path(data_input)
    if path.exists():
        return path

    candidate = Path(DATA_DIR) / path
    if candidate.exists():
        return candidate

    raise FileNotFoundError(
        f"Data input not found: {data_input}. Expected a JSON file or a dataset directory."
    )


def get_dataset_name(data_input: str | os.PathLike[str]) -> str:
    """Return a stable dataset name used for processed subdirectories."""
    path = resolve_data_input_path(data_input)
    if path.is_dir():
        return path.name

    raw_root = Path(DATA_DIR)
    try:
        rel = path.relative_to(raw_root)
    except ValueError:
        return path.parent.name if path.parent.name else path.stem

    if len(rel.parts) >= 2:
        return rel.parts[0]
    return path.stem


def get_dataset_processed_dir(data_input: str | os.PathLike[str]) -> Path:
    return Path(PROCESSED_DIR) / get_dataset_name(data_input)


def get_pattern_report_path(data_input: str | os.PathLike[str]) -> Path:
    return get_dataset_processed_dir(data_input) / "pattern_report.json"


def get_habit_profile_path(data_input: str | os.PathLike[str]) -> Path:
    return get_dataset_processed_dir(data_input) / "habit_profile.json"


def get_eval_report_path(data_input: str | os.PathLike[str]) -> Path:
    return get_dataset_processed_dir(data_input) / "eval_report.json"


def get_prediction_output_path(
    data_input: str | os.PathLike[str],
    prediction_index: int,
) -> Path:
    return get_dataset_processed_dir(data_input) / f"prediction_idx{prediction_index}.json"

# ── RAG / retrieval settings ──────────────────────────────────────────────────
TOP_K_SIMILAR:    int = 3   # similar trajectories injected as few-shots
CONTEXT_WINDOW:   int = 5   # recent activities included as context
RETRIEVAL_MODE:   str = os.getenv("RETRIEVAL_MODE", "symbolic").lower()
RETRIEVAL_HISTORY_WINDOW: int = int(os.getenv("RETRIEVAL_HISTORY_WINDOW", "5"))
RETRIEVAL_EMBEDDING_MODEL: str = os.getenv(
    "RETRIEVAL_EMBEDDING_MODEL",
    "text-embedding-3-small",
)
RETRIEVAL_SYMBOLIC_WEIGHT: float = float(
    os.getenv("RETRIEVAL_SYMBOLIC_WEIGHT", "0.65")
)
RETRIEVAL_EMBEDDING_WEIGHT: float = float(
    os.getenv("RETRIEVAL_EMBEDDING_WEIGHT", "0.35")
)

# ── Time-slot boundaries (hour, 24-h clock) ───────────────────────────────────
# Each slot: [start_hour, end_hour)  (night wraps midnight)
TIME_SLOT_BOUNDS: dict = {
    "morning":   (5,  11),
    "noon":      (11, 14),
    "afternoon": (14, 18),
    "evening":   (18, 22),
    "night":     (22, 29),   # 29 means ≥22 or <5
}

# ── Prediction settings ───────────────────────────────────────────────────────
PREDICT_N_STEPS: int = 3   # how many future activities to predict

# ── Evaluation settings ───────────────────────────────────────────────────────
EVAL_MAX_SAMPLES: int        = 10    # max LLM calls during one eval run
EVAL_MIN_HISTORY: int        = 3     # minimum activities before query point
EVAL_INTER_CALL_DELAY: float = 1.0   # seconds between consecutive LLM calls
EVAL_REPORT_PATH: str        = "data/processed/eval_report.json"
