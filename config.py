"""
Configuration file for Cross-Lingual Text Classification
"""

# Model Configuration
MODEL_NAME = "joeddav/xlm-roberta-large-xnli"  # Zero-shot classification model
CACHE_DIR = "./model_cache"

# Default genres (can be overridden at runtime)
DEFAULT_GENRES = [
    "news",
    "sports",
    "entertainment",
    "technology",
    "politics",
    "business",
    "science",
    "health",
    "education",
    "lifestyle"
]

# Supported languages (XLM-RoBERTa supports 100+ languages)
SUPPORTED_LANGUAGES = [
    "en", "es", "fr", "de", "it", "pt", "nl", "pl", "ru", "ar",
    "zh", "ja", "ko", "hi", "ta", "te", "bn", "ur", "vi", "th"
]

# API Configuration
API_HOST = "0.0.0.0"
API_PORT = 5000
DEBUG_MODE = True

# Inference Configuration
MAX_LENGTH = 512
BATCH_SIZE = 8
DEVICE = "cuda"  # Change to "cpu" if no GPU available

# Confidence threshold
MIN_CONFIDENCE = 0.0
