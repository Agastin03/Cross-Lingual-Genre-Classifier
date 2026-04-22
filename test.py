from classifier import CrossLingualGenreClassifier

# Initialize (downloads model on first run - takes a few minutes)
print("Loading classifier...")
classifier = CrossLingualGenreClassifier()

# Test with English
text = "The team won the championship game last night."
result = classifier.classify(text)

print(f"\nText: {text}")
print(f"Genre: {result['predicted_genre']}")
print(f"Confidence: {result['confidence']:.2%}")
print("\nAll scores:")
for genre, score in result['all_scores'].items():
    print(f"  {genre}: {score:.2%}")