import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import pickle

# Page configuration
st.set_page_config(
    page_title="Gemstone Classifier",
    page_icon="💎",
    layout="centered"
)

# Title and description
st.title("💎 Gemstone Classifier")
st.markdown("Upload a gemstone image and the AI will identify it!")

# Load the saved model and classes
@st.cache_resource
def load_models():
    model = load_model('gemstone_classifier.h5')
    with open('class_names.pkl', 'rb') as f:
        class_names = pickle.load(f)
    with open('preprocessing_info.pkl', 'rb') as f:
        preprocess_info = pickle.load(f)
    return model, class_names, preprocess_info

try:
    model, class_names, preprocess_info = load_models()
    st.success(f"✅ Model loaded! Ready to classify {len(class_names)} gemstone types.")
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Get image dimensions
IMG_HEIGHT = preprocess_info['img_height']
IMG_WIDTH = preprocess_info['img_width']

# File uploader
uploaded_file = st.file_uploader(
    "Choose a gemstone image...",
    type=['jpg', 'jpeg', 'png'],
    help="Upload a clear image of a gemstone for classification"
)

# Function to preprocess image
def preprocess_image(image):
    # Resize image
    image = image.resize((IMG_WIDTH, IMG_HEIGHT))
    # Convert to array
    img_array = np.array(image).astype('float32')
    # Add batch dimension
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# Function to make prediction
def predict(image):
    processed_img = preprocess_image(image)
    predictions = model.predict(processed_img, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    confidence = np.max(predictions[0]) * 100
    return predicted_class_idx, confidence, predictions[0]

# Display prediction when image is uploaded
if uploaded_file is not None:
    # Display the uploaded image
    col1, col2 = st.columns([1, 1])
    
    with col1:
        image = Image.open(uploaded_file).convert('RGB')
        st.image(image, caption="Uploaded Gemstone", use_column_width=True)
    
    # Make prediction
    with st.spinner('🔍 Analyzing gemstone...'):
        predicted_idx, confidence, all_probs = predict(image)
        predicted_class = class_names[predicted_idx]
    
    # Show results
    with col2:
        st.markdown("### 📊 Prediction Results")
        st.markdown(f"**Predicted Gemstone:**")
        st.markdown(f"<h2 style='color: #4CAF50;'>{predicted_class}</h2>", 
                   unsafe_allow_html=True)
        st.markdown(f"**Confidence:** {confidence:.2f}%")
        
        # Show confidence gauge
        st.progress(int(confidence))
        
        # Show top-5 predictions
        st.markdown("### 🔝 Top-5 Predictions")
        top5_idx = np.argsort(all_probs)[::-1][:5]
        for rank, idx in enumerate(top5_idx, 1):
            prob = all_probs[idx] * 100
            st.markdown(f"{rank}. **{class_names[idx]}** - {prob:.2f}%")
            st.progress(int(prob))

# Add information sidebar
with st.sidebar:
    st.markdown("## ℹ️ About")
    st.markdown("""
    This gemstone classifier uses **EfficientNetB0** with transfer learning 
    to identify different types of gemstones from images.
    
    ### Model Details:
    - Architecture: EfficientNetB0 (fine-tuned)
    - Input size: 224×224 pixels
    - Training: 30 epochs (phase 1) + 15 epochs (fine-tuning)
    
    ### Supported Gemstones:
    """)
    
    # Display class names in columns
    cols = st.columns(2)
    for i, gemstone in enumerate(class_names):
        cols[i % 2].markdown(f"• {gemstone}")
    
    st.markdown("""
    ---
    ### How to use:
    1. Upload a clear image of a gemstone
    2. Wait for the AI to analyze
    3. View the prediction results
    
    **Note:** For best results, use well-lit, focused images of single gemstones.
    """)

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using TensorFlow and Streamlit")