"""
Modern image encoder using CLIP and other state-of-the-art models
"""
import torch
import torch.nn.functional as F
from transformers import CLIPProcessor, CLIPModel
from sentence_transformers import SentenceTransformer
import numpy as np
from PIL import Image
from typing import Union, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ImageEncoder:
    """
    Modern image encoder supporting multiple state-of-the-art models
    """
    
    def __init__(self, model_name: str = "clip"):
        """
        Initialize the image encoder
        
        Args:
            model_name: Model to use ('clip', 'sentence-transformer', 'resnet')
        """
        self.model_name = model_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")
        
        if model_name == "clip":
            self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
            self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            self.model.to(self.device)
            
        elif model_name == "sentence-transformer":
            self.model = SentenceTransformer('clip-ViT-B-32')
            
        else:
            raise ValueError(f"Unsupported model: {model_name}")
    
    def encode_image(self, image: Union[str, Image.Image]) -> np.ndarray:
        """
        Encode a single image to feature vector
        
        Args:
            image: Path to image file or PIL Image object
            
        Returns:
            Feature vector as numpy array
        """
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        
        if self.model_name == "clip":
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            with torch.no_grad():
                image_features = self.model.get_image_features(**inputs)
                image_features = F.normalize(image_features, p=2, dim=1)
                
            return image_features.cpu().numpy().flatten()
            
        elif self.model_name == "sentence-transformer":
            return self.model.encode(image)
    
    def encode_images_batch(self, images: List[Union[str, Image.Image]], batch_size: int = 32) -> np.ndarray:
        """
        Encode multiple images in batches
        
        Args:
            images: List of image paths or PIL Image objects
            batch_size: Batch size for processing
            
        Returns:
            Feature matrix as numpy array
        """
        features = []
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            batch_features = []
            
            for img in batch:
                feature = self.encode_image(img)
                batch_features.append(feature)
            
            features.extend(batch_features)
            logger.info(f"Processed batch {i//batch_size + 1}/{(len(images) + batch_size - 1)//batch_size}")
        
        return np.array(features)
    
    def encode_text(self, text: str) -> np.ndarray:
        """
        Encode text query (only available for CLIP model)
        
        Args:
            text: Text query
            
        Returns:
            Feature vector as numpy array
        """
        if self.model_name != "clip":
            raise ValueError("Text encoding only available for CLIP model")
        
        inputs = self.processor(text=[text], return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            text_features = self.model.get_text_features(**inputs)
            text_features = F.normalize(text_features, p=2, dim=1)
            
        return text_features.cpu().numpy().flatten()
