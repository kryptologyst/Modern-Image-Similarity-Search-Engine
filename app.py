"""
Streamlit web application for Image Similarity Search Engine
"""
import streamlit as st
import os
import sys
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import io
import base64

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.similarity_engine import ImageSimilarityEngine
from src.mock_data import MockDataGenerator

# Page config
st.set_page_config(
    page_title="Image Similarity Search Engine",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .search-container {
        background-color: #f8f9fa;
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .result-card {
        border: 1px solid #ddd;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem;
        background-color: white;
    }
    .similarity-score {
        background-color: #e3f2fd;
        padding: 0.5rem;
        border-radius: 5px;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_engine(model_name="clip"):
    """Load and cache the similarity engine"""
    return ImageSimilarityEngine(model_name=model_name)

@st.cache_data
def setup_mock_data():
    """Setup mock data if needed"""
    data_dir = "data"
    if not os.path.exists(os.path.join(data_dir, "images")):
        with st.spinner("Setting up mock data..."):
            generator = MockDataGenerator(data_dir)
            generator.generate_sample_images(50)
        return True
    return False

def display_image_grid(results, cols=5):
    """Display search results in a grid"""
    if not results:
        st.warning("No results found.")
        return
    
    # Create columns for grid display
    columns = st.columns(cols)
    
    for i, result in enumerate(results):
        col_idx = i % cols
        
        with columns[col_idx]:
            try:
                img = Image.open(result['path'])
                st.image(img, caption=f"Similarity: {result['similarity']:.3f}", use_column_width=True)
                st.caption(f"📁 {result['filename']}")
            except Exception as e:
                st.error(f"Error loading image: {e}")

def main():
    # Header
    st.markdown('<h1 class="main-header">🔍 Image Similarity Search Engine</h1>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Model selection
        model_name = st.selectbox(
            "Select Model",
            ["clip", "sentence-transformer"],
            help="CLIP supports both image and text queries"
        )
        
        # Number of results
        num_results = st.slider("Number of Results", 1, 20, 5)
        
        # Setup data button
        if st.button("🔄 Setup Mock Data"):
            setup_mock_data()
            st.success("Mock data setup complete!")
        
        # Database info
        st.subheader("📊 Database Info")
        data_dir = "data/images"
        if os.path.exists(data_dir):
            num_images = len([f for f in os.listdir(data_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
            st.metric("Total Images", num_images)
        else:
            st.warning("No image database found. Click 'Setup Mock Data' to create sample images.")
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["🖼️ Image Search", "📝 Text Search", "ℹ️ About"])
    
    with tab1:
        st.markdown('<div class="search-container">', unsafe_allow_html=True)
        st.subheader("Search by Image")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Upload an image to find similar ones",
            type=['jpg', 'jpeg', 'png', 'bmp'],
            help="Upload an image to search for visually similar images in the database"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            col1, col2 = st.columns([1, 2])
            
            with col1:
                image = Image.open(uploaded_file)
                st.image(image, caption="Query Image", use_column_width=True)
            
            with col2:
                if st.button("🔍 Search Similar Images", type="primary"):
                    # Check if database exists
                    if not os.path.exists("data/images"):
                        st.error("No image database found. Please setup mock data first.")
                    else:
                        with st.spinner("Searching for similar images..."):
                            try:
                                # Load engine and build database
                                engine = load_engine(model_name)
                                engine.build_database("data/images")
                                
                                # Search for similar images
                                results = engine.search_by_image(image, k=num_results)
                                
                                # Display results
                                st.subheader("🎯 Search Results")
                                display_image_grid(results)
                                
                            except Exception as e:
                                st.error(f"Search failed: {str(e)}")
        
        st.markdown('</div>', unsafe_allow_html=True)
    
    with tab2:
        if model_name == "clip":
            st.markdown('<div class="search-container">', unsafe_allow_html=True)
            st.subheader("Search by Text Description")
            
            # Text input
            text_query = st.text_input(
                "Describe what you're looking for",
                placeholder="e.g., 'red circle', 'blue square', 'green triangle'",
                help="Enter a text description to find matching images"
            )
            
            if text_query and st.button("🔍 Search by Text", type="primary"):
                # Check if database exists
                if not os.path.exists("data/images"):
                    st.error("No image database found. Please setup mock data first.")
                else:
                    with st.spinner("Searching for matching images..."):
                        try:
                            # Load engine and build database
                            engine = load_engine(model_name)
                            engine.build_database("data/images")
                            
                            # Search by text
                            results = engine.search_by_text(text_query, k=num_results)
                            
                            # Display results
                            st.subheader(f"🎯 Results for: '{text_query}'")
                            display_image_grid(results)
                            
                        except Exception as e:
                            st.error(f"Search failed: {str(e)}")
            
            st.markdown('</div>', unsafe_allow_html=True)
        else:
            st.info("Text search is only available with the CLIP model. Please select CLIP in the sidebar.")
    
    with tab3:
        st.markdown("""
        ## 🚀 Modern Image Similarity Search Engine
        
        This application demonstrates state-of-the-art image similarity search using:
        
        ### 🧠 AI Models
        - **CLIP (Contrastive Language-Image Pre-training)**: Supports both image and text queries
        - **Sentence Transformers**: Optimized for image similarity tasks
        
        ### ⚡ Technical Features
        - **FAISS Vector Database**: Efficient similarity search with millions of images
        - **Batch Processing**: Optimized for large image collections
        - **Modern Architecture**: Modular, extensible design
        - **Web Interface**: User-friendly Streamlit application
        
        ### 🎯 Use Cases
        - **E-commerce**: Find similar products
        - **Content Management**: Organize image libraries
        - **Research**: Analyze visual patterns
        - **Creative Tools**: Inspiration and reference finding
        
        ### 🔧 How It Works
        1. **Feature Extraction**: Deep learning models convert images to high-dimensional vectors
        2. **Vector Database**: FAISS indexes vectors for fast similarity search
        3. **Similarity Matching**: Cosine similarity finds the most similar images
        4. **Results Ranking**: Returns top-k most similar images with confidence scores
        
        ### 📊 Performance
        - Supports thousands of images with sub-second search times
        - Scalable architecture for production deployments
        - GPU acceleration when available
        
        ---
        
        **Built with**: PyTorch, Transformers, FAISS, Streamlit
        """)

if __name__ == "__main__":
    main()
