"""
Cross-Lingual Genre Classifier
Zero-shot classification for any genre across multiple languages
"""

import torch
from transformers import pipeline
import config
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CrossLingualGenreClassifier:
    """
    Multilingual zero-shot text classifier for genre classification
    """
    
    def __init__(self, model_name=None, device=None):
        """
        Initialize the classifier
        
        Args:
            model_name: Hugging Face model name (default from config)
            device: 'cuda' or 'cpu' (default from config)
        """
        self.model_name = model_name or config.MODEL_NAME
        self.device = device or config.DEVICE
        
        # Check if CUDA is available
        if self.device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU")
            self.device = "cpu"
        
        logger.info(f"Loading model: {self.model_name}")
        logger.info(f"Using device: {self.device}")
        
        # Initialize zero-shot classification pipeline
        self.classifier = pipeline(
            "zero-shot-classification",
            model=self.model_name,
            device=0 if self.device == "cuda" else -1
        )
        
        logger.info("Model loaded successfully!")
    
    def classify(self, text, genres=None, multi_label=False):
        """
        Classify text into genres
        
        Args:
            text: Input text (any language)
            genres: List of genre labels (if None, uses default)
            multi_label: Whether to allow multiple genres (default: False)
        
        Returns:
            Dictionary with classification results and scores
        """
        if genres is None:
            genres = config.DEFAULT_GENRES
        
        if not text or not text.strip():
            raise ValueError("Input text cannot be empty")
        
        if not genres or len(genres) == 0:
            raise ValueError("Genres list cannot be empty")
        
        logger.info(f"Classifying text with {len(genres)} genres")
        
        # Perform zero-shot classification
        result = self.classifier(
            text,
            candidate_labels=genres,
            multi_label=multi_label
        )
        
        # Format results
        formatted_result = {
            "text": text,
            "predicted_genre": result["labels"][0],
            "confidence": result["scores"][0],
            "all_scores": {
                label: score 
                for label, score in zip(result["labels"], result["scores"])
            }
        }
        
        return formatted_result
    
    def classify_batch(self, texts, genres=None, multi_label=False):
        """
        Classify multiple texts at once
        
        Args:
            texts: List of input texts
            genres: List of genre labels
            multi_label: Whether to allow multiple genres
        
        Returns:
            List of classification results
        """
        results = []
        for text in texts:
            try:
                result = self.classify(text, genres, multi_label)
                results.append(result)
            except Exception as e:
                logger.error(f"Error classifying text: {e}")
                results.append({
                    "text": text,
                    "error": str(e)
                })
        
        return results
    
    def get_top_n_genres(self, text, genres=None, top_n=3):
        """
        Get top N genres with their confidence scores
        
        Args:
            text: Input text
            genres: List of genre labels
            top_n: Number of top genres to return
        
        Returns:
            List of tuples (genre, score)
        """
        result = self.classify(text, genres, multi_label=True)
        
        top_genres = []
        for label, score in result["all_scores"].items():
            top_genres.append((label, score))
            if len(top_genres) >= top_n:
                break
        
        return top_genres


if __name__ == "__main__":
    # Test the classifier
    classifier = CrossLingualGenreClassifier()
    
    # Test with different languages
    test_texts = [
        "The stock market reached record highs today as investors reacted positively to economic data.",
        "El equipo ganó el partido de fútbol con un marcador de 3-1.",
        "Les scientifiques ont découvert une nouvelle espèce dans l'océan Pacifique.",
        "இந்திய கிரிக்கெட் அணி இன்று போட்டியில் வெற்றி பெற்றது."
    ]
    
    for text in test_texts:
        result = classifier.classify(text)
        print(f"\nText: {result['text'][:50]}...")
        print(f"Genre: {result['predicted_genre']}")
        print(f"Confidence: {result['confidence']:.4f}")
