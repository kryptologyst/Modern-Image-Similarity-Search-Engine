"""
Main similarity search engine combining encoder and vector database
"""
import os
import numpy as np
from typing import List, Tuple, Optional, Union
from PIL import Image
import logging

from .image_encoder import ImageEncoder
from .vector_database import VectorDatabase

logger = logging.getLogger(__name__)

class ImageSimilarityEngine:
    """
    Complete image similarity search engine
    """
    
    def __init__(self, model_name: str = "clip", index_type: str = "flat"):
        """
        Initialize the similarity engine
        
        Args:
            model_name: Encoder model to use
            index_type: Vector database index type
        """
        self.encoder = ImageEncoder(model_name)
        self.db = None
        self.model_name = model_name
        self.index_type = index_type
        
        # Get feature dimension by encoding a dummy image
        dummy_image = Image.new('RGB', (224, 224), color='white')
        dummy_features = self.encoder.encode_image(dummy_image)
        self.feature_dim = len(dummy_features)
        
        logger.info(f"Initialized engine with {model_name} encoder, feature dim: {self.feature_dim}")
    
    def build_database(self, image_folder: str, extensions: List[str] = ['.jpg', '.jpeg', '.png', '.bmp']):
        """
        Build vector database from image folder
        
        Args:
            image_folder: Path to folder containing images
            extensions: Supported image extensions
        """
        # Find all image files
        image_paths = []
        for root, dirs, files in os.walk(image_folder):
            for file in files:
                if any(file.lower().endswith(ext) for ext in extensions):
                    image_paths.append(os.path.join(root, file))
        
        if not image_paths:
            raise ValueError(f"No images found in {image_folder}")
        
        logger.info(f"Found {len(image_paths)} images")
        
        # Initialize database
        self.db = VectorDatabase(self.feature_dim, self.index_type)
        
        # Extract features and build database
        logger.info("Extracting features...")
        features = self.encoder.encode_images_batch(image_paths)
        
        # Create metadata
        metadata = []
        for path in image_paths:
            metadata.append({
                'filename': os.path.basename(path),
                'path': path,
                'size': os.path.getsize(path)
            })
        
        self.db.add_vectors(features, image_paths, metadata)
        logger.info("Database built successfully!")
    
    def search_by_image(self, query_image: Union[str, Image.Image], k: int = 5) -> List[dict]:
        """
        Search for similar images using an image query
        
        Args:
            query_image: Query image path or PIL Image
            k: Number of results to return
            
        Returns:
            List of result dictionaries
        """
        if self.db is None:
            raise ValueError("Database not built. Call build_database() first.")
        
        # Extract features from query image
        query_features = self.encoder.encode_image(query_image)
        
        # Search database
        similarities, paths, metadata = self.db.search(query_features, k)
        
        # Format results
        results = []
        for sim, path, meta in zip(similarities, paths, metadata):
            results.append({
                'similarity': float(sim),
                'path': path,
                'filename': meta.get('filename', os.path.basename(path)),
                'metadata': meta
            })
        
        return results
    
    def search_by_text(self, query_text: str, k: int = 5) -> List[dict]:
        """
        Search for images using text query (CLIP only)
        
        Args:
            query_text: Text description
            k: Number of results to return
            
        Returns:
            List of result dictionaries
        """
        if self.model_name != "clip":
            raise ValueError("Text search only available with CLIP model")
        
        if self.db is None:
            raise ValueError("Database not built. Call build_database() first.")
        
        # Extract features from text
        query_features = self.encoder.encode_text(query_text)
        
        # Search database
        similarities, paths, metadata = self.db.search(query_features, k)
        
        # Format results
        results = []
        for sim, path, meta in zip(similarities, paths, metadata):
            results.append({
                'similarity': float(sim),
                'path': path,
                'filename': meta.get('filename', os.path.basename(path)),
                'metadata': meta
            })
        
        return results
    
    def save_database(self, filepath: str):
        """Save the vector database"""
        if self.db is None:
            raise ValueError("No database to save")
        self.db.save(filepath)
    
    def load_database(self, filepath: str):
        """Load a pre-built vector database"""
        self.db = VectorDatabase(self.feature_dim, self.index_type)
        self.db.load(filepath)
    
    def get_stats(self) -> dict:
        """Get engine statistics"""
        stats = {
            'model_name': self.model_name,
            'feature_dim': self.feature_dim,
            'index_type': self.index_type
        }
        
        if self.db is not None:
            stats.update(self.db.get_stats())
        
        return stats
