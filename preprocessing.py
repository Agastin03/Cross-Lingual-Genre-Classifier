"""
Data preprocessing utilities for cross-lingual text classification
"""

import re
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class TextPreprocessor:
    """
    Preprocess text data for classification
    """
    
    def __init__(self, lowercase=False, remove_urls=True, remove_extra_spaces=True):
        """
        Initialize preprocessor
        
        Args:
            lowercase: Convert text to lowercase
            remove_urls: Remove URLs from text
            remove_extra_spaces: Remove extra whitespace
        """
        self.lowercase = lowercase
        self.remove_urls = remove_urls
        self.remove_extra_spaces = remove_extra_spaces
    
    def clean_text(self, text):
        """
        Clean a single text string
        
        Args:
            text: Input text
        
        Returns:
            Cleaned text
        """
        if not isinstance(text, str):
            return ""
        
        # Remove URLs
        if self.remove_urls:
            text = re.sub(r'http\S+|www.\S+', '', text)
        
        # Remove extra spaces
        if self.remove_extra_spaces:
            text = re.sub(r'\s+', ' ', text)
            text = text.strip()
        
        # Convert to lowercase
        if self.lowercase:
            text = text.lower()
        
        return text
    
    def process_batch(self, texts):
        """
        Process a batch of texts
        
        Args:
            texts: List of text strings
        
        Returns:
            List of cleaned texts
        """
        return [self.clean_text(text) for text in texts]
    
    def load_from_csv(self, file_path, text_column='text'):
        """
        Load texts from CSV file
        
        Args:
            file_path: Path to CSV file
            text_column: Name of column containing text
        
        Returns:
            List of texts
        """
        try:
            df = pd.read_csv(file_path)
            if text_column not in df.columns:
                raise ValueError(f"Column '{text_column}' not found in CSV")
            
            texts = df[text_column].tolist()
            return self.process_batch(texts)
        
        except Exception as e:
            logger.error(f"Error loading CSV: {e}")
            raise
    
    def load_from_txt(self, file_path):
        """
        Load texts from text file (one per line)
        
        Args:
            file_path: Path to text file
        
        Returns:
            List of texts
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                texts = [line.strip() for line in f if line.strip()]
            
            return self.process_batch(texts)
        
        except Exception as e:
            logger.error(f"Error loading text file: {e}")
            raise
    
    def save_to_csv(self, texts, labels, scores, output_path):
        """
        Save classification results to CSV
        
        Args:
            texts: List of input texts
            labels: List of predicted labels
            scores: List of confidence scores
            output_path: Path to save CSV
        """
        df = pd.DataFrame({
            'text': texts,
            'predicted_genre': labels,
            'confidence_score': scores
        })
        
        df.to_csv(output_path, index=False, encoding='utf-8')
        logger.info(f"Results saved to {output_path}")


def detect_language(text):
    """
    Simple language detection based on character sets
    
    Args:
        text: Input text
    
    Returns:
        Detected language code (approximate)
    """
    # Check for common character ranges
    if re.search(r'[\u0600-\u06FF]', text):
        return 'ar'  # Arabic
    elif re.search(r'[\u4E00-\u9FFF]', text):
        return 'zh'  # Chinese
    elif re.search(r'[\u3040-\u309F\u30A0-\u30FF]', text):
        return 'ja'  # Japanese
    elif re.search(r'[\uAC00-\uD7AF]', text):
        return 'ko'  # Korean
    elif re.search(r'[\u0900-\u097F]', text):
        return 'hi'  # Hindi
    elif re.search(r'[\u0B80-\u0BFF]', text):
        return 'ta'  # Tamil
    elif re.search(r'[\u0C00-\u0C7F]', text):
        return 'te'  # Telugu
    elif re.search(r'[\u0980-\u09FF]', text):
        return 'bn'  # Bengali
    elif re.search(r'[\u0400-\u04FF]', text):
        return 'ru'  # Russian
    else:
        return 'en'  # Default to English for Latin scripts


if __name__ == "__main__":
    # Test preprocessor
    preprocessor = TextPreprocessor()
    
    test_texts = [
        "Check out this link: https://example.com   and visit   our site!",
        "   Multiple    spaces    everywhere   ",
        "UPPERCASE TEXT EXAMPLE"
    ]
    
    print("Original texts:")
    for text in test_texts:
        print(f"  '{text}'")
    
    print("\nCleaned texts:")
    cleaned = preprocessor.process_batch(test_texts)
    for text in cleaned:
        print(f"  '{text}'")
