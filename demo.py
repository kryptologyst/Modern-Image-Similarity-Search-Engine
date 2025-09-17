#!/usr/bin/env python3
"""
Demo script for the Image Similarity Search Engine
Run this to test the core functionality without the web interface
"""
import os
import sys
from PIL import Image
import logging

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.similarity_engine import ImageSimilarityEngine
from src.mock_data import MockDataGenerator

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    """Main demo function"""
    print("🔍 Image Similarity Search Engine Demo")
    print("=" * 50)
    
    # Setup mock data
    print("\n1. Setting up mock data...")
    generator = MockDataGenerator()
    generator.generate_sample_images(30)
    print(f"✅ Generated sample images in {generator.images_dir}")
    
    # Initialize engine
    print("\n2. Initializing search engine...")
    engine = ImageSimilarityEngine(model_name="clip")
    print(f"✅ Engine initialized with {engine.model_name} model")
    
    # Build database
    print("\n3. Building vector database...")
    engine.build_database(generator.images_dir)
    stats = engine.get_stats()
    print(f"✅ Database built with {stats['total_vectors']} images")
    
    # Test image search
    print("\n4. Testing image similarity search...")
    image_files = [f for f in os.listdir(generator.images_dir) if f.endswith('.jpg')]
    if image_files:
        query_image_path = os.path.join(generator.images_dir, image_files[0])
        results = engine.search_by_image(query_image_path, k=5)
        
        print(f"Query image: {image_files[0]}")
        print("Top 5 similar images:")
        for i, result in enumerate(results, 1):
            print(f"  {i}. {result['filename']} (similarity: {result['similarity']:.3f})")
    
    # Test text search
    print("\n5. Testing text-based search...")
    text_queries = ["red circle", "blue square", "green triangle"]
    
    for query in text_queries:
        try:
            results = engine.search_by_text(query, k=3)
            print(f"\nQuery: '{query}'")
            print("Top 3 matches:")
            for i, result in enumerate(results, 1):
                print(f"  {i}. {result['filename']} (similarity: {result['similarity']:.3f})")
        except Exception as e:
            print(f"Error with query '{query}': {e}")
    
    # Save database
    print("\n6. Saving database...")
    db_path = "demo_database"
    engine.save_database(db_path)
    print(f"✅ Database saved to {db_path}")
    
    print("\n🎉 Demo completed successfully!")
    print("\nNext steps:")
    print("- Run 'streamlit run app.py' to start the web interface")
    print("- Add your own images to data/images/ folder")
    print("- Experiment with different models and queries")

if __name__ == "__main__":
    main()
