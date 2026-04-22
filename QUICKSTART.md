# Quick Start Guide

Get up and running with Cross-Lingual Genre Classification in 5 minutes!

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

⏱️ This will take 2-3 minutes depending on your internet speed.

## Step 2: Test the Classifier

### Quick Test (Python)

Create a file `test.py`:

```python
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
```

Run it:
```bash
python test.py
```

### Quick Test (Command Line)

```bash
python inference.py --text "Scientists discovered a new planet in a distant galaxy."
```

## Step 3: Try Different Languages

```python
from classifier import CrossLingualGenreClassifier

classifier = CrossLingualGenreClassifier()

# Test multiple languages
texts = {
    "English": "The stock market crashed today.",
    "Spanish": "El mercado de valores cayó hoy.",
    "Tamil": "பங்குச் சந்தை இன்று வீழ்ச்சியடைந்தது.",
    "Arabic": "انهار سوق الأسهم اليوم."
}

for lang, text in texts.items():
    result = classifier.classify(text)
    print(f"{lang}: {result['predicted_genre']} ({result['confidence']:.0%})")
```

## Step 4: Use Custom Genres

```python
from classifier import CrossLingualGenreClassifier

classifier = CrossLingualGenreClassifier()

# Define your own genres!
my_genres = ["recipe", "tutorial", "review", "story", "question"]

text = "First, preheat the oven to 350 degrees. Mix flour and sugar..."
result = classifier.classify(text, genres=my_genres)

print(f"Genre: {result['predicted_genre']}")
print(f"Confidence: {result['confidence']:.2%}")
```

## Step 5: Launch Web Interface

### Terminal 1 - Start API:
```bash
python api.py
```

### Terminal 2 - Open Browser:
Open `web_interface.html` in your browser and start classifying!

## Common First-Time Issues

### Issue: Model Download Slow
**Solution**: First run downloads ~1.5GB. Be patient! Model is cached after first download.

### Issue: Out of Memory
**Solution**: Edit `config.py` and change:
```python
DEVICE = "cpu"  # Instead of "cuda"
```

### Issue: Import Error
**Solution**: Make sure you installed dependencies:
```bash
pip install -r requirements.txt
```

## Next Steps

1. ✅ Read the full [README.md](README.md)
2. ✅ Run [examples.py](examples.py) to see all features
3. ✅ Try the [REST API](api.py) for integration
4. ✅ Customize genres for your specific use case

## Minimal Working Example

The simplest possible code:

```python
from classifier import CrossLingualGenreClassifier

clf = CrossLingualGenreClassifier()
result = clf.classify("Your text here")
print(result['predicted_genre'])
```

That's it! 🎉

## Quick Reference

| Task | Command |
|------|---------|
| Single text | `python inference.py --text "..."` |
| From file | `python inference.py --file input.txt` |
| Custom genres | `python inference.py --text "..." --genres news sports tech` |
| Start API | `python api.py` |
| Run examples | `python examples.py` |
| GPU mode | Edit config.py: `DEVICE = "cuda"` |
| CPU mode | Edit config.py: `DEVICE = "cpu"` |

Happy classifying! 🚀
