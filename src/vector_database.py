"""
Vector database implementation using FAISS for efficient similarity search
"""
import faiss
import numpy as np
import pickle
import os
from typing import List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

class VectorDatabase:
    """
    FAISS-based vector database for efficient similarity search
    """
    
    def __init__(self, dimension: int, index_type: str = "flat"):
        """
        Initialize vector database
        
        Args:
            dimension: Dimension of feature vectors
            index_type: Type of FAISS index ('flat', 'ivf', 'hnsw')
        """
        self.dimension = dimension
        self.index_type = index_type
        self.index = None
        self.image_paths = []
        self.metadata = []
        
        self._create_index()
    
    def _create_index(self):
        """Create FAISS index based on specified type"""
        if self.index_type == "flat":
            self.index = faiss.IndexFlatIP(self.dimension)  # Inner product (cosine similarity)
        elif self.index_type == "ivf":
            quantizer = faiss.IndexFlatIP(self.dimension)
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, 100)
        elif self.index_type == "hnsw":
            self.index = faiss.IndexHNSWFlat(self.dimension, 32)
        else:
            raise ValueError(f"Unsupported index type: {self.index_type}")
    
    def add_vectors(self, vectors: np.ndarray, image_paths: List[str], metadata: Optional[List[dict]] = None):
        """
        Add vectors to the database
        
        Args:
            vectors: Feature vectors to add
            image_paths: Corresponding image paths
            metadata: Optional metadata for each image
        """
        # Normalize vectors for cosine similarity
        vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
        
        if self.index_type == "ivf" and not self.index.is_trained:
            logger.info("Training IVF index...")
            self.index.train(vectors)
        
        self.index.add(vectors.astype(np.float32))
        self.image_paths.extend(image_paths)
        
        if metadata is None:
            metadata = [{}] * len(image_paths)
        self.metadata.extend(metadata)
        
        logger.info(f"Added {len(vectors)} vectors to database. Total: {self.index.ntotal}")
    
    def search(self, query_vector: np.ndarray, k: int = 5) -> Tuple[List[float], List[str], List[dict]]:
        """
        Search for similar vectors
        
        Args:
            query_vector: Query feature vector
            k: Number of results to return
            
        Returns:
            Tuple of (similarities, image_paths, metadata)
        """
        # Normalize query vector
        query_vector = query_vector / np.linalg.norm(query_vector)
        query_vector = query_vector.reshape(1, -1).astype(np.float32)
        
        similarities, indices = self.index.search(query_vector, k)
        
        result_paths = [self.image_paths[idx] for idx in indices[0]]
        result_metadata = [self.metadata[idx] for idx in indices[0]]
        
        return similarities[0].tolist(), result_paths, result_metadata
    
    def save(self, filepath: str):
        """Save the database to disk"""
        # Save FAISS index
        faiss.write_index(self.index, f"{filepath}.index")
        
        # Save metadata
        with open(f"{filepath}.pkl", "wb") as f:
            pickle.dump({
                "image_paths": self.image_paths,
                "metadata": self.metadata,
                "dimension": self.dimension,
                "index_type": self.index_type
            }, f)
        
        logger.info(f"Database saved to {filepath}")
    
    def load(self, filepath: str):
        """Load the database from disk"""
        # Load FAISS index
        self.index = faiss.read_index(f"{filepath}.index")
        
        # Load metadata
        with open(f"{filepath}.pkl", "rb") as f:
            data = pickle.load(f)
            self.image_paths = data["image_paths"]
            self.metadata = data["metadata"]
            self.dimension = data["dimension"]
            self.index_type = data["index_type"]
        
        logger.info(f"Database loaded from {filepath}")
    
    def get_stats(self) -> dict:
        """Get database statistics"""
        return {
            "total_vectors": self.index.ntotal,
            "dimension": self.dimension,
            "index_type": self.index_type,
            "total_images": len(self.image_paths)
        }
