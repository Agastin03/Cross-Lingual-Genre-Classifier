"""
Example usage of the Cross-Lingual Genre Classifier
Demonstrates different ways to use the classifier
"""

from classifier import CrossLingualGenreClassifier
from preprocessing import TextPreprocessor
import config


def example_single_classification():
    """Example: Classify a single text"""
    print("="*60)
    print("EXAMPLE 1: Single Text Classification")
    print("="*60)
    
    classifier = CrossLingualGenreClassifier()
    
    # English text
    text = "The stock market rallied today as investors responded positively to the Federal Reserve's interest rate decision."
    result = classifier.classify(text)
    
    print(f"\nText: {result['text']}")
    print(f"Predicted Genre: {result['predicted_genre']}")
    print(f"Confidence: {result['confidence']:.4f}")
    print("\nAll Scores:")
    for genre, score in result['all_scores'].items():
        print(f"  {genre}: {score:.4f}")


def example_multilingual():
    """Example: Classify texts in different languages"""
    print("\n" + "="*60)
    print("EXAMPLE 2: Multilingual Classification")
    print("="*60)
    
    classifier = CrossLingualGenreClassifier()
    
    texts = {
        "English": "Scientists discover a new species of fish in the Amazon rainforest.",
        "Spanish": "El equipo de fútbol ganó el campeonato nacional después de una emocionante final.",
        "French": "La nouvelle application de santé aide les utilisateurs à suivre leur bien-être quotidien.",
        "Tamil": "இன்றைய தொழில்நுட்ப மாநாட்டில் செயற்கை நுண்ணறிவு குறித்து விவாதிக்கப்பட்டது.",
        "Hindi": "नई शिक्षा नीति छात्रों के लिए अधिक अवसर प्रदान करती है।",
        "Arabic": "أطلقت الشركة منتجًا جديدًا في مجال التكنولوجيا.",
        "Chinese": "这项新的科学研究可能会改变我们对宇宙的理解。"
    }
    
    for language, text in texts.items():
        result = classifier.classify(text)
        print(f"\n{language}:")
        print(f"  Text: {text[:60]}...")
        print(f"  Genre: {result['predicted_genre']} ({result['confidence']:.4f})")


def example_custom_genres():
    """Example: Use custom genre categories"""
    print("\n" + "="*60)
    print("EXAMPLE 3: Custom Genre Categories")
    print("="*60)
    
    classifier = CrossLingualGenreClassifier()
    
    # Define custom genres for movie reviews
    custom_genres = [
        "action movie review",
        "comedy movie review",
        "drama movie review",
        "horror movie review",
        "romance movie review",
        "documentary review"
    ]
    
    text = "This thriller kept me on the edge of my seat with its suspenseful plot twists and intense action sequences."
    
    result = classifier.classify(text, genres=custom_genres)
    
    print(f"\nCustom Genres: {', '.join(custom_genres)}")
    print(f"\nText: {text}")
    print(f"Predicted Genre: {result['predicted_genre']}")
    print(f"Confidence: {result['confidence']:.4f}")


def example_top_n_genres():
    """Example: Get top N genre predictions"""
    print("\n" + "="*60)
    print("EXAMPLE 4: Top N Genre Predictions")
    print("="*60)
    
    classifier = CrossLingualGenreClassifier()
    
    text = "The government announced new policies regarding environmental protection and climate change initiatives."
    
    top_genres = classifier.get_top_n_genres(text, top_n=5)
    
    print(f"\nText: {text}")
    print("\nTop 5 Genres:")
    for i, (genre, score) in enumerate(top_genres, 1):
        print(f"  {i}. {genre}: {score:.4f}")


def example_batch_processing():
    """Example: Process multiple texts at once"""
    print("\n" + "="*60)
    print("EXAMPLE 5: Batch Processing")
    print("="*60)
    
    classifier = CrossLingualGenreClassifier()
    
    texts = [
        "The new smartphone features advanced AI capabilities and 5G connectivity.",
        "The basketball team won the championship in overtime.",
        "Researchers published findings on a breakthrough cancer treatment.",
        "The concert featured performances by multiple award-winning artists."
    ]
    
    results = classifier.classify_batch(texts)
    
    print(f"\nProcessed {len(results)} texts:\n")
    for i, result in enumerate(results, 1):
        print(f"{i}. {result['text'][:50]}...")
        print(f"   Genre: {result['predicted_genre']} ({result['confidence']:.4f})\n")


def example_with_preprocessing():
    """Example: Use preprocessing utilities"""
    print("\n" + "="*60)
    print("EXAMPLE 6: Text Preprocessing")
    print("="*60)
    
    preprocessor = TextPreprocessor(
        lowercase=False,
        remove_urls=True,
        remove_extra_spaces=True
    )
    
    messy_text = "Check out this link: https://example.com   The stock    market is   doing well today!"
    
    cleaned_text = preprocessor.clean_text(messy_text)
    
    print(f"Original: {messy_text}")
    print(f"Cleaned:  {cleaned_text}")
    
    # Classify cleaned text
    classifier = CrossLingualGenreClassifier()
    result = classifier.classify(cleaned_text)
    
    print(f"\nGenre: {result['predicted_genre']} ({result['confidence']:.4f})")


def example_domain_specific():
    """Example: Domain-specific classification"""
    print("\n" + "="*60)
    print("EXAMPLE 7: Domain-Specific Classification")
    print("="*60)
    
    classifier = CrossLingualGenreClassifier()
    
    # Medical domain genres
    medical_genres = [
        "clinical trial",
        "case report",
        "medical research",
        "patient education",
        "medical news",
        "treatment guidelines"
    ]
    
    text = "A randomized controlled trial was conducted to evaluate the efficacy of the new drug in treating diabetes."
    
    result = classifier.classify(text, genres=medical_genres)
    
    print(f"\nDomain: Medical")
    print(f"Text: {text}")
    print(f"\nPredicted Genre: {result['predicted_genre']}")
    print(f"Confidence: {result['confidence']:.4f}")


if __name__ == "__main__":
    print("\n" + "🌍 CROSS-LINGUAL GENRE CLASSIFIER - EXAMPLES ".center(60, "="))
    print("\nThese examples demonstrate various features of the classifier.\n")
    
    # Run all examples
    example_single_classification()
    example_multilingual()
    example_custom_genres()
    example_top_n_genres()
    example_batch_processing()
    example_with_preprocessing()
    example_domain_specific()
    
    print("\n" + "="*60)
    print("All examples completed!")
    print("="*60)
