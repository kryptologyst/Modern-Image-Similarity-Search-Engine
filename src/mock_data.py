"""
Mock data generator for testing the image similarity search engine
"""
import os
import requests
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from typing import List
import logging

logger = logging.getLogger(__name__)

class MockDataGenerator:
    """
    Generate mock images and data for testing
    """
    
    def __init__(self, data_dir: str = "data"):
        """
        Initialize mock data generator
        
        Args:
            data_dir: Directory to store mock data
        """
        self.data_dir = data_dir
        self.images_dir = os.path.join(data_dir, "images")
        os.makedirs(self.images_dir, exist_ok=True)
    
    def generate_sample_images(self, num_images: int = 50):
        """
        Generate sample images with different patterns and colors
        
        Args:
            num_images: Number of images to generate
        """
        categories = {
            'red_circles': {'color': (255, 100, 100), 'shape': 'circle'},
            'blue_squares': {'color': (100, 100, 255), 'shape': 'square'},
            'green_triangles': {'color': (100, 255, 100), 'shape': 'triangle'},
            'yellow_stars': {'color': (255, 255, 100), 'shape': 'star'},
            'purple_hexagons': {'color': (200, 100, 255), 'shape': 'hexagon'}
        }
        
        images_per_category = num_images // len(categories)
        
        for category, props in categories.items():
            for i in range(images_per_category):
                self._create_shape_image(
                    category, 
                    props['color'], 
                    props['shape'], 
                    i
                )
        
        logger.info(f"Generated {num_images} sample images in {self.images_dir}")
    
    def _create_shape_image(self, category: str, color: tuple, shape: str, index: int):
        """Create an image with a specific shape and color"""
        img = Image.new('RGB', (224, 224), color=(240, 240, 240))
        draw = ImageDraw.Draw(img)
        
        # Add some noise/variation
        noise_factor = np.random.randint(0, 50)
        if noise_factor > 0:
            color = tuple(max(0, min(255, c + np.random.randint(-noise_factor, noise_factor + 1))) for c in color)
        
        center_x, center_y = 112, 112
        size = np.random.randint(40, 80)
        
        if shape == 'circle':
            draw.ellipse([center_x-size, center_y-size, center_x+size, center_y+size], fill=color)
        elif shape == 'square':
            draw.rectangle([center_x-size, center_y-size, center_x+size, center_y+size], fill=color)
        elif shape == 'triangle':
            points = [
                (center_x, center_y-size),
                (center_x-size, center_y+size),
                (center_x+size, center_y+size)
            ]
            draw.polygon(points, fill=color)
        elif shape == 'star':
            self._draw_star(draw, center_x, center_y, size, color)
        elif shape == 'hexagon':
            self._draw_hexagon(draw, center_x, center_y, size, color)
        
        # Add some random dots for variation
        for _ in range(np.random.randint(0, 5)):
            x = np.random.randint(0, 224)
            y = np.random.randint(0, 224)
            dot_size = np.random.randint(2, 8)
            dot_color = tuple(np.random.randint(0, 256, 3))
            draw.ellipse([x-dot_size, y-dot_size, x+dot_size, y+dot_size], fill=dot_color)
        
        filename = f"{category}_{index:03d}.jpg"
        img.save(os.path.join(self.images_dir, filename))
    
    def _draw_star(self, draw, cx, cy, size, color):
        """Draw a star shape"""
        points = []
        for i in range(10):
            angle = i * np.pi / 5
            if i % 2 == 0:
                r = size
            else:
                r = size * 0.5
            x = cx + r * np.cos(angle - np.pi/2)
            y = cy + r * np.sin(angle - np.pi/2)
            points.append((x, y))
        draw.polygon(points, fill=color)
    
    def _draw_hexagon(self, draw, cx, cy, size, color):
        """Draw a hexagon shape"""
        points = []
        for i in range(6):
            angle = i * np.pi / 3
            x = cx + size * np.cos(angle)
            y = cy + size * np.sin(angle)
            points.append((x, y))
        draw.polygon(points, fill=color)
    
    def download_sample_images(self, urls: List[str]):
        """
        Download sample images from URLs
        
        Args:
            urls: List of image URLs to download
        """
        for i, url in enumerate(urls):
            try:
                response = requests.get(url, timeout=10)
                response.raise_for_status()
                
                filename = f"downloaded_{i:03d}.jpg"
                filepath = os.path.join(self.images_dir, filename)
                
                with open(filepath, 'wb') as f:
                    f.write(response.content)
                
                logger.info(f"Downloaded {filename}")
                
            except Exception as e:
                logger.error(f"Failed to download {url}: {e}")
    
    def get_sample_urls(self) -> List[str]:
        """Get a list of sample image URLs for testing"""
        return [
            "https://picsum.photos/224/224?random=1",
            "https://picsum.photos/224/224?random=2",
            "https://picsum.photos/224/224?random=3",
            "https://picsum.photos/224/224?random=4",
            "https://picsum.photos/224/224?random=5",
            "https://picsum.photos/224/224?random=6",
            "https://picsum.photos/224/224?random=7",
            "https://picsum.photos/224/224?random=8",
            "https://picsum.photos/224/224?random=9",
            "https://picsum.photos/224/224?random=10"
        ]
