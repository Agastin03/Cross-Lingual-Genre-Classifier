"""
Flask API for Cross-Lingual Genre Classification
Provides REST API endpoints for classification
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
from classifier import CrossLingualGenreClassifier
from preprocessing import TextPreprocessor, detect_language
import config
import logging

# Initialize Flask app
app = Flask(__name__)
CORS(app)  # Enable CORS for all routes
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize classifier (loaded once at startup)
classifier = None
preprocessor = TextPreprocessor()


def get_classifier():
    """Lazy load classifier"""
    global classifier
    if classifier is None:
        logger.info("Loading classifier...")
        classifier = CrossLingualGenreClassifier()
    return classifier


@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "model": config.MODEL_NAME
    })


@app.route('/classify', methods=['POST'])
def classify():
    """
    Classify a single text
    
    Request JSON:
    {
        "text": "Your text here",
        "genres": ["genre1", "genre2", ...],  // optional
        "top_n": 3  // optional
    }
    
    Response JSON:
    {
        "text": "...",
        "predicted_genre": "...",
        "confidence": 0.95,
        "all_scores": {...},
        "detected_language": "en"
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({"error": "Missing 'text' field in request"}), 400
        
        text = data['text']
        genres = data.get('genres', config.DEFAULT_GENRES)
        
        # Preprocess text
        cleaned_text = preprocessor.clean_text(text)
        
        if not cleaned_text:
            return jsonify({"error": "Text is empty after preprocessing"}), 400
        
        # Detect language
        lang = detect_language(cleaned_text)
        
        # Classify
        clf = get_classifier()
        result = clf.classify(cleaned_text, genres=genres)
        result['detected_language'] = lang
        
        return jsonify(result)
    
    except Exception as e:
        logger.error(f"Classification error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/classify/batch', methods=['POST'])
def classify_batch():
    """
    Classify multiple texts
    
    Request JSON:
    {
        "texts": ["text1", "text2", ...],
        "genres": ["genre1", "genre2", ...]  // optional
    }
    
    Response JSON:
    {
        "results": [
            {"text": "...", "predicted_genre": "...", ...},
            ...
        ],
        "total": 10,
        "successful": 10
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'texts' not in data:
            return jsonify({"error": "Missing 'texts' field in request"}), 400
        
        texts = data['texts']
        genres = data.get('genres', config.DEFAULT_GENRES)
        
        if not isinstance(texts, list):
            return jsonify({"error": "'texts' must be a list"}), 400
        
        # Preprocess texts
        cleaned_texts = preprocessor.process_batch(texts)
        
        # Classify
        clf = get_classifier()
        results = clf.classify_batch(cleaned_texts, genres=genres)
        
        # Add language detection
        for result in results:
            if 'error' not in result:
                result['detected_language'] = detect_language(result['text'])
        
        successful = sum(1 for r in results if 'error' not in r)
        
        return jsonify({
            "results": results,
            "total": len(results),
            "successful": successful
        })
    
    except Exception as e:
        logger.error(f"Batch classification error: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/genres', methods=['GET'])
def get_genres():
    """Get default genres"""
    return jsonify({
        "default_genres": config.DEFAULT_GENRES,
        "note": "You can provide custom genres in the classification request"
    })


@app.route('/languages', methods=['GET'])
def get_languages():
    """Get supported languages"""
    return jsonify({
        "supported_languages": config.SUPPORTED_LANGUAGES,
        "note": "Model supports 100+ languages via XLM-RoBERTa"
    })


@app.route('/top-genres', methods=['POST'])
def top_genres():
    """
    Get top N genres for a text
    
    Request JSON:
    {
        "text": "Your text here",
        "genres": ["genre1", "genre2", ...],  // optional
        "top_n": 5  // optional, default 3
    }
    
    Response JSON:
    {
        "text": "...",
        "top_genres": [
            {"genre": "news", "score": 0.85},
            {"genre": "politics", "score": 0.10},
            ...
        ]
    }
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({"error": "Missing 'text' field in request"}), 400
        
        text = data['text']
        genres = data.get('genres', config.DEFAULT_GENRES)
        top_n = data.get('top_n', 3)
        
        # Preprocess text
        cleaned_text = preprocessor.clean_text(text)
        
        # Get top genres
        clf = get_classifier()
        top_genres_list = clf.get_top_n_genres(cleaned_text, genres=genres, top_n=top_n)
        
        return jsonify({
            "text": cleaned_text,
            "top_genres": [
                {"genre": genre, "score": float(score)}
                for genre, score in top_genres_list
            ],
            "detected_language": detect_language(cleaned_text)
        })
    
    except Exception as e:
        logger.error(f"Top genres error: {e}")
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(
        host=config.API_HOST,
        port=config.API_PORT,
        debug=config.DEBUG_MODE
    )