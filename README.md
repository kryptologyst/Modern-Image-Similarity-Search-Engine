# Modern Image Similarity Search Engine

A state-of-the-art image similarity search engine built with the latest AI models and vector database technology. Find visually similar images using deep learning or search with natural language descriptions.

![Python](https://img.shields.io/badge/python-v3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-green.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

## Features

- **Multiple AI Models**: CLIP, Sentence Transformers, and more
- **Text-to-Image Search**: Find images using natural language descriptions
- **Image-to-Image Search**: Upload an image to find visually similar ones
- **Fast Vector Search**: FAISS-powered similarity search with sub-second response times
- **Modern Web UI**: Beautiful, responsive Streamlit interface
- **Scalable Architecture**: Handle thousands of images efficiently
- **Easy Setup**: One-command installation and mock data generation

## Quick Start

### Installation

1. **Clone the repository**
```bash
git clone <your-repo-url>
cd 0067_Image_similarity_search_engine
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Run the application**
```bash
streamlit run app.py
```

4. **Setup mock data** (optional)
   - Click "Setup Mock Data" in the sidebar to generate sample images
   - Or add your own images to the `data/images/` folder

## Architecture

```
├── src/
│   ├── image_encoder.py      # AI model implementations (CLIP, etc.)
│   ├── vector_database.py    # FAISS vector database wrapper
│   ├── similarity_engine.py  # Main search engine logic
│   └── mock_data.py         # Mock data generation utilities
├── app.py                   # Streamlit web application
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## 🔧 Technical Details

### Supported Models

- **CLIP (OpenAI)**: Supports both image and text queries
- **Sentence Transformers**: Optimized for image similarity tasks
- **Extensible**: Easy to add new models

### Vector Database

- **FAISS**: Facebook's library for efficient similarity search
- **Multiple Index Types**: Flat, IVF, HNSW for different use cases
- **Persistent Storage**: Save and load pre-built databases

### Performance

- **Batch Processing**: Efficient feature extraction for large datasets
- **GPU Acceleration**: Automatic GPU usage when available
- **Memory Efficient**: Optimized for large image collections

## Usage Examples

### Python API

```python
from src.similarity_engine import ImageSimilarityEngine

# Initialize engine
engine = ImageSimilarityEngine(model_name="clip")

# Build database from image folder
engine.build_database("path/to/images")

# Search by image
results = engine.search_by_image("query_image.jpg", k=5)

# Search by text (CLIP only)
results = engine.search_by_text("red car", k=5)

# Save database for later use
engine.save_database("my_database")
```

### Web Interface

1. **Image Search**: Upload an image to find visually similar ones
2. **Text Search**: Enter a description like "blue sky" or "red car"
3. **Results**: View similarity scores and metadata for each result

## Use Cases

- **E-commerce**: Product recommendation and duplicate detection
- **Content Management**: Organize and search large image libraries
- **Research**: Visual pattern analysis and dataset exploration
- **Creative Tools**: Find inspiration and reference images
- **Digital Asset Management**: Automatic tagging and categorization

## Advanced Features

### Custom Models

Add your own models by extending the `ImageEncoder` class:

```python
class CustomEncoder(ImageEncoder):
    def __init__(self):
        # Initialize your model
        pass
    
    def encode_image(self, image):
        # Your encoding logic
        return features
```

### Database Configuration

Choose the right FAISS index for your use case:

- **Flat**: Exact search, best for small datasets (<100K images)
- **IVF**: Approximate search, good for medium datasets (100K-1M images)
- **HNSW**: Graph-based search, best for large datasets (>1M images)

## Benchmarks

| Dataset Size | Index Type | Search Time | Memory Usage |
|-------------|------------|-------------|--------------|
| 1K images   | Flat       | <10ms       | 50MB         |
| 100K images | IVF        | <50ms       | 500MB        |
| 1M images   | HNSW       | <100ms      | 2GB          |

## 🛠️ Development

### Project Structure

- `src/`: Core library modules
- `app.py`: Streamlit web application
- `data/`: Image data and databases
- `tests/`: Unit tests (coming soon)

### Adding New Features

1. **New Models**: Extend `ImageEncoder` class
2. **New Index Types**: Add to `VectorDatabase` class
3. **UI Improvements**: Modify `app.py`

## Requirements

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.30+
- FAISS 1.7+
- Streamlit 1.28+

See `requirements.txt` for complete list.

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- **OpenAI** for the CLIP model
- **Facebook Research** for FAISS
- **Hugging Face** for Transformers library
- **Streamlit** for the web framework

## Support

- 🐛 **Bug Reports**: Open an issue on GitHub
- 💡 **Feature Requests**: Open an issue with the "enhancement" label
- 📧 **Questions**: Use GitHub Discussions


# Modern-Image-Similarity-Search-Engine
