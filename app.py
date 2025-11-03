import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from torchvision import transforms
from transformers import BertTokenizer, BertModel
from PIL import Image
import re
import nltk
from nltk.corpus import stopwords
import streamlit as st
import pandas as pd
import warnings

# Suppress harmless warnings
warnings.filterwarnings('ignore')

# --- 1. Download NLTK stopwords (Cached) ---
@st.cache_resource
def load_nltk_data():
    try:
        nltk.data.find('corpus/stopwords')
    except LookupError:
        print("Downloading NLTK stopwords...")
        nltk.download('stopwords')
load_nltk_data()

# --- 2. Define the Model Class ---
class MemeFusionModel(nn.Module):
    def __init__(self, img_dim=512, text_dim=768, num_classes=3, hidden_dim=256):
        super().__init__()
        self.img_layer = nn.Linear(img_dim, hidden_dim)
        self.txt_layer = nn.Linear(text_dim, hidden_dim)
        self.gate_layer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid()
        )
        self.classifier = nn.Sequential(
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, num_classes)
        )
    
    def forward(self, img_features, text_features):
        img_processed = self.img_layer(img_features)
        txt_processed = self.txt_layer(text_features)
        combined_features = torch.cat((img_processed, txt_processed), dim=1)
        gate = self.gate_layer(combined_features)
        fused_features = (gate * img_processed) + ((1 - gate) * txt_processed)
        return self.classifier(fused_features), gate

# --- 3. Define Preprocessing Functions ---
def preprocess_text(text):
    stop_words = set(stopwords.words('english'))
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text)
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

def preprocess_image(image_bytes):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    image = Image.open(image_bytes).convert('RGB')
    return transform(image).unsqueeze(0)

# --- 4. Define Feature Extraction Function ---
def extract_features(image_tensor, text, resnet_model, bert_model, bert_tokenizer, device):
    image_tensor = image_tensor.to(device)
    with torch.no_grad():
        image_features = resnet_model(image_tensor) 
    
    cleaned_text = preprocess_text(text)
    inputs = bert_tokenizer(cleaned_text, return_tensors='pt', truncation=True, padding=True, max_length=128).to(device)
    with torch.no_grad():
        outputs = bert_model(**inputs)
        text_features = outputs.last_hidden_state[:, 0, :]
        
    return image_features, text_features

# --- 5. Model Loading (Cached) ---
@st.cache_resource
def load_models():
    print("Loading models...")
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    fusion_model = MemeFusionModel().to(DEVICE)
    fusion_model.load_state_dict(torch.load("best_fusion_model.pth", map_location=DEVICE))
    fusion_model.eval()
    
    resnet_model = resnet18(weights=ResNet18_Weights.DEFAULT)
    resnet_model = nn.Sequential(*list(resnet_model.children())[:-1], nn.Flatten()).to(DEVICE)
    resnet_model.eval()
    
    bert_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    bert_model = BertModel.from_pretrained('bert-base-uncased').to(DEVICE)
    bert_model.eval()
    
    print("✅ All models loaded.")
    return fusion_model, resnet_model, bert_model, bert_tokenizer, DEVICE

# Load models once
fusion_model, resnet_model, bert_model, bert_tokenizer, DEVICE = load_models()

# --- 6. Streamlit UI ---
st.set_page_config(page_title="Meme Sentiment Analyzer", layout="wide")

# --- Main Page ---
st.title("Multimodal Meme Sentiment Analyzer 🧐")
st.markdown("This app uses a **Gated Fusion Model** to predict meme sentiment.")

col1, col2 = st.columns(2)

with col1:
    st.header("Input Meme")
    uploaded_image = st.file_uploader("Upload a meme image", type=["jpg", "png", "jpeg"])
    meme_text = st.text_input("Enter the text from the meme", "")

    if uploaded_image:
        st.image(uploaded_image, caption="Uploaded Meme", use_column_width=True)

with col2:
    st.header("Prediction")
    
    if st.button("Analyze Sentiment", use_container_width=True):
        if uploaded_image is not None and meme_text:
            with st.spinner("Analyzing..."):
                try:
                    # 1. Preprocess
                    image_tensor = preprocess_image(uploaded_image)
                    
                    # 2. Extract features
                    img_features, txt_features = extract_features(
                        image_tensor, meme_text, resnet_model, bert_model, bert_tokenizer, DEVICE
                    )
                    
                    # 3. Get prediction AND gate value
                    with torch.no_grad():
                        outputs, gate = fusion_model(img_features, txt_features)
                    
                    # 4. Convert output to label
                    probabilities = torch.softmax(outputs, dim=1)
                    confidence, predicted_idx = torch.max(probabilities, 1)
                    
                    class_map = {0: 'Negative', 1: 'Neutral', 2: 'Positive'}
                    prediction = class_map[predicted_idx.item()]
                    conf_score = confidence.item()
                    
                    # 5. Display results
                    if prediction == "Positive":
                        st.success(f"Predicted Sentiment: Positive ({conf_score:.2%})")
                    elif prediction == "Negative":
                        st.error(f"Predicted Sentiment: Negative ({conf_score:.2%})")
                    else:
                        st.info(f"Predicted Sentiment: Neutral ({conf_score:.2%})")
                    
                    # 6. Display Model Focus
                    st.subheader("Model Focus (XAI)")
                    
                    gate_value = gate.mean().item()
                    
                    st.write("This bar shows how the model weighted the inputs:")
                    st.write(f"**Image Focus:** {gate_value:.1%}")
                    st.progress(gate_value)
                    st.write(f"**Text Focus:** {1 - gate_value:.1%}")

                    st.subheader("Full Probabilities")
                    probs_list = probabilities.cpu().numpy()[0]
                    probs_data = {
                        'Sentiment': [class_map[i] for i in range(len(probs_list))],
                        'Confidence': [f"{p:.2%}" for p in probs_list]
                    }
                    st.dataframe(pd.DataFrame(probs_data), use_container_width=True)

                except Exception as e:
                    st.error(f"An error occurred: {e}")
        
        elif uploaded_image is None:
            st.warning("Please upload an image.")
        else:
            st.warning("Please enter the meme text.")

# --- 7. 🔥 NEW: Performance Details (in an expander) ---
st.divider()

# --- 🛑 PASTE YOUR REPORT TEXT HERE 🛑 ---
# (Make sure to run generate_report.py to get this!)
CLASSIFICATION_REPORT_TEXT = """
              precision    recall  f1-score   support

    negative       0.20      0.10      0.13       126
     neutral       0.30      0.15      0.20       441
    positive       0.62      0.85      0.72       832

    accuracy                           0.57      1399
   macro avg       0.37      0.37      0.35      1399
weighted avg       0.51      0.57      0.52      1399
""" # (This is a placeholder, paste your real one from the terminal!)
# --- 🛑 END OF PASTE AREA 🛑 ---

with st.expander("Show Model Performance & Details"):
    st.header("Model Performance (on Test Set)")
    st.write("""
    This Gated Attention model achieved **57.04% accuracy** on the validation set. 
    Its performance across classes is detailed below:
    """)
    st.code(CLASSIFICATION_REPORT_TEXT, language="text")
    
    st.header("Confusion Matrix")
    st.write("This matrix shows where the model gets confused (Rows: True, Cols: Predicted).")
    try:
        # This will now be wider because it's on the main page
        st.image("confusion_matrix.png", use_container_width=True)
    except FileNotFoundError:
        st.error("Error: 'confusion_matrix.png' not found.")
        st.warning("Please run 'python generate_report.py' in your terminal to create this file.")