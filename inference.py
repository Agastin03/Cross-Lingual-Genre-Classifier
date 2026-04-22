"""
Command-line interface for cross-lingual genre classification
"""

import argparse
import json
from classifier import CrossLingualGenreClassifier
from preprocessing import TextPreprocessor
import config


def main():
    parser = argparse.ArgumentParser(
        description="Cross-Lingual Genre Classification"
    )
    
    parser.add_argument(
        "--text",
        type=str,
        help="Input text to classify"
    )
    
    parser.add_argument(
        "--file",
        type=str,
        help="Path to text file (one text per line)"
    )
    
    parser.add_argument(
        "--csv",
        type=str,
        help="Path to CSV file with text column"
    )
    
    parser.add_argument(
        "--text-column",
        type=str,
        default="text",
        help="Name of text column in CSV (default: 'text')"
    )
    
    parser.add_argument(
        "--genres",
        type=str,
        nargs="+",
        help="List of genres to classify into (space-separated)"
    )
    
    parser.add_argument(
        "--top-n",
        type=int,
        default=3,
        help="Number of top genres to return (default: 3)"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        help="Path to save results (JSON format)"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        choices=["cuda", "cpu"],
        default=config.DEVICE,
        help="Device to use for inference"
    )
    
    args = parser.parse_args()
    
    # Initialize classifier
    print("Initializing classifier...")
    classifier = CrossLingualGenreClassifier(device=args.device)
    preprocessor = TextPreprocessor()
    
    # Get genres
    genres = args.genres if args.genres else config.DEFAULT_GENRES
    print(f"Using genres: {', '.join(genres)}")
    
    # Process input
    results = []
    
    if args.text:
        # Single text classification
        cleaned_text = preprocessor.clean_text(args.text)
        result = classifier.classify(cleaned_text, genres=genres)
        
        print("\n" + "="*50)
        print("CLASSIFICATION RESULT")
        print("="*50)
        print(f"Text: {result['text'][:100]}...")
        print(f"Predicted Genre: {result['predicted_genre']}")
        print(f"Confidence: {result['confidence']:.4f}")
        print("\nAll Scores:")
        for genre, score in result['all_scores'].items():
            print(f"  {genre}: {score:.4f}")
        
        results.append(result)
    
    elif args.file:
        # Batch processing from text file
        texts = preprocessor.load_from_txt(args.file)
        print(f"\nProcessing {len(texts)} texts from file...")
        
        results = classifier.classify_batch(texts, genres=genres)
        
        print("\n" + "="*50)
        print("CLASSIFICATION RESULTS")
        print("="*50)
        for i, result in enumerate(results, 1):
            if "error" in result:
                print(f"\n{i}. ERROR: {result['error']}")
            else:
                print(f"\n{i}. {result['text'][:50]}...")
                print(f"   Genre: {result['predicted_genre']} ({result['confidence']:.4f})")
    
    elif args.csv:
        # Batch processing from CSV
        texts = preprocessor.load_from_csv(args.csv, args.text_column)
        print(f"\nProcessing {len(texts)} texts from CSV...")
        
        results = classifier.classify_batch(texts, genres=genres)
        
        # Save to CSV
        if args.output and args.output.endswith('.csv'):
            labels = [r.get('predicted_genre', 'ERROR') for r in results]
            scores = [r.get('confidence', 0.0) for r in results]
            preprocessor.save_to_csv(texts, labels, scores, args.output)
        
        print("\n" + "="*50)
        print("CLASSIFICATION RESULTS")
        print("="*50)
        for i, result in enumerate(results, 1):
            if "error" in result:
                print(f"\n{i}. ERROR: {result['error']}")
            else:
                print(f"\n{i}. {result['text'][:50]}...")
                print(f"   Genre: {result['predicted_genre']} ({result['confidence']:.4f})")
    
    else:
        print("Error: Please provide --text, --file, or --csv")
        parser.print_help()
        return
    
    # Save results to JSON if output specified
    if args.output and args.output.endswith('.json'):
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
