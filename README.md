# Cross-Lingual Genre Classification System

A powerful AI-based system for classifying text into genres across multiple languages using zero-shot classification.

## 🌟 Features

- **Multilingual Support**: Works with 100+ languages including English, Spanish, French, Arabic, Chinese, Japanese, Hindi, Tamil, Telugu, and more
- **Zero-Shot Classification**: Classify into ANY genre categories without training data
- **Dynamic Genres**: Define custom genres at runtime based on your needs
- **Confidence Scores**: Get probability scores for all genre categories
- **Multiple Interfaces**: Command-line, Python API, REST API, and Web UI
- **Batch Processing**: Classify multiple texts efficiently
- **Language Detection**: Automatically detects input language

## 📋 Requirements

- Python 3.8 or higher
- 4GB+ RAM (8GB+ recommended)
- GPU optional (but recommended for faster processing)

## 🚀 Installation

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Model (First Run)

The model will automatically download on first use (~1.5GB). Ensure you have internet connection.

## 💻 Usage

### Option 1: Python API

```python
from classifier import CrossLingualGenreClassifier

# Initialize classifier
classifier = CrossLingualGenreClassifier()

# Classify text
result = classifier.classify(
    "The stock market reached new highs today.",
    genres=["news", "sports", "entertainment", "business"]
)

print(f"Genre: {result['predicted_genre']}")
print(f"Confidence: {result['confidence']:.2%}")
```

### Option 2: Command Line

**Single text:**
```bash
python inference.py --text "Your text here" --genres news sports tech
```

**From file:**
```bash
python inference.py --file input.txt --genres news sports entertainment
```

**From CSV:**
```bash
python inference.py --csv data.csv --text-column "text" --output results.json
```

### Option 3: REST API

**Start the server:**
```bash
python api.py
```

**Make requests:**
```bash
curl -X POST http://localhost:5000/classify \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Your text here",
    "genres": ["news", "sports", "entertainment"]
  }'
```

### Option 4: Web Interface

1. Start the API server:
```bash
python api.py
```

2. Open `web_interface.html` in your browser

3. Enter text and classify!

## 📁 Project Structure

```
cross-lingual-classifier/
├── config.py              # Configuration settings
├── classifier.py          # Main classifier class
├── preprocessing.py       # Text preprocessing utilities
├── inference.py          # Command-line interface
├── api.py                # Flask REST API
├── web_interface.html    # Web UI
├── examples.py           # Usage examples
├── requirements.txt      # Python dependencies
└── README.md            # This file
```

## 🎯 Examples

### Example 1: Default Genres

```python
from classifier import CrossLingualGenreClassifier

classifier = CrossLingualGenreClassifier()

text = "Scientists discovered a new species in the Amazon."
result = classifier.classify(text)

# Output:
# Genre: science
# Confidence: 0.89
```

### Example 2: Custom Genres

```python
# Movie review classification
custom_genres = [
    "action movie",
    "comedy movie", 
    "drama movie",
    "horror movie"
]

text = "This thriller kept me on the edge of my seat!"
result = classifier.classify(text, genres=custom_genres)
```

### Example 3: Multilingual

```python
# Works with any language!
texts = {
    "English": "The team won the championship.",
    "Spanish": "El equipo ganó el campeonato.",
    "Tamil": "அணி சாம்பியன்ஷிப்பை வென்றது.",
    "Arabic": "فاز الفريق بالبطولة."
}

for lang, text in texts.items():
    result = classifier.classify(text)
    print(f"{lang}: {result['predicted_genre']}")
```

### Example 4: Batch Processing

```python
texts = [
    "Stock prices surged today.",
    "The football match ended 2-1.",
    "New smartphone released."
]

results = classifier.classify_batch(texts)
for r in results:
    print(f"{r['text']}: {r['predicted_genre']}")
```

### Example 5: Top N Genres

```python
text = "Government announces new climate policy."
top_genres = classifier.get_top_n_genres(text, top_n=3)

# Output:
# 1. politics: 0.75
# 2. news: 0.15
# 3. science: 0.08
```

## 🔧 Configuration

Edit `config.py` to customize:

```python
# Model settings
MODEL_NAME = "joeddav/xlm-roberta-large-xnli"
DEVICE = "cuda"  # or "cpu"

# Default genres
DEFAULT_GENRES = [
    "news", "sports", "entertainment", 
    "technology", "politics", "business"
]

# API settings
API_PORT = 5000
```

## 🌍 Supported Languages

The model supports 100+ languages including:

- **European**: English, Spanish, French, German, Italian, Portuguese, Dutch, Polish, Russian
- **Asian**: Chinese, Japanese, Korean, Hindi, Tamil, Telugu, Bengali, Thai, Vietnamese
- **Middle Eastern**: Arabic, Hebrew, Urdu, Persian
- **And many more!**

## 📊 API Endpoints

### POST /classify
Classify a single text.

**Request:**
```json
{
  "text": "Your text here",
  "genres": ["genre1", "genre2"]
}
```

**Response:**
```json
{
  "text": "Your text here",
  "predicted_genre": "genre1",
  "confidence": 0.95,
  "all_scores": {
    "genre1": 0.95,
    "genre2": 0.05
  },
  "detected_language": "en"
}
```

### POST /classify/batch
Classify multiple texts.

**Request:**
```json
{
  "texts": ["text1", "text2"],
  "genres": ["genre1", "genre2"]
}
```

### GET /genres
Get default genre list.

### GET /languages
Get supported languages.

### GET /health
Health check endpoint.

## 🎨 Use Cases

1. **Content Categorization**: Automatically tag articles, posts, documents
2. **Multilingual CMS**: Classify content in multiple languages
3. **Social Media Analysis**: Categorize tweets, posts, comments
4. **Research**: Analyze text corpora across languages
5. **E-commerce**: Categorize product descriptions, reviews
6. **News Aggregation**: Classify news articles by topic
7. **Customer Support**: Route tickets by category
8. **Academic**: Classify research papers, abstracts

## ⚡ Performance Tips

1. **Use GPU**: Set `DEVICE = "cuda"` for 5-10x speedup
2. **Batch Processing**: Process multiple texts together
3. **Limit Genres**: Fewer genre options = faster classification
4. **Cache Model**: Model loads once and stays in memory

## 🐛 Troubleshooting

### Model Download Issues
- Ensure stable internet connection
- Check disk space (need ~2GB)
- Try manual download: `huggingface-cli download joeddav/xlm-roberta-large-xnli`

### Out of Memory
- Reduce `MAX_LENGTH` in config.py
- Use `DEVICE = "cpu"` instead of GPU
- Process fewer texts in batch

### API Connection Issues
- Check if Flask server is running: `python api.py`
- Verify port 5000 is not in use
- Update `API_PORT` in config.py if needed

## 📝 Notes

- First run will download the model (~1.5GB)
- GPU recommended but not required
- Works offline after initial model download
- Zero-shot means no training data needed
- Define genres in plain English (works best)

## 🔮 Advanced Usage

### Custom Preprocessing

```python
from preprocessing import TextPreprocessor

preprocessor = TextPreprocessor(
    lowercase=False,
    remove_urls=True,
    remove_extra_spaces=True
)

clean_text = preprocessor.clean_text(messy_text)
```

### Multi-Label Classification

```python
# Allow text to have multiple genres
result = classifier.classify(
    text,
    genres=custom_genres,
    multi_label=True
)
```

### Domain-Specific Classification

```python
# Medical domain example
medical_genres = [
    "clinical trial",
    "case report", 
    "medical research",
    "patient education"
]

result = classifier.classify(medical_text, genres=medical_genres)
```

## 📚 Additional Resources

- Model: [XLM-RoBERTa on Hugging Face](https://huggingface.co/joeddav/xlm-roberta-large-xnli)
- Transformers: [Hugging Face Transformers](https://huggingface.co/docs/transformers)
- Zero-Shot: [Zero-Shot Classification Guide](https://huggingface.co/tasks/zero-shot-classification)

## 🤝 Support

For issues or questions:
1. Check the examples: `python examples.py`
2. Review this README
3. Test with simple examples first
4. Verify all dependencies are installed

## ⚖️ License

This project uses open-source models and libraries. Check individual component licenses.

---

**Happy Classifying! 🎉**
