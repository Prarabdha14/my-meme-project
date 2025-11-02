import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
from torchvision import transforms
from transformers import BertTokenizer, BertModel
from PIL import Image
import re
import nltk
from nltk.corpus import stopwords
import warnings

# Suppress harmless warnings
warnings.filterwarnings('ignore')

# --- 1. Download NLTK stopwords ---
# This is needed for text preprocessing
try:
    nltk.data.find('corpus/stopwords')
except LookupError:
    print("Downloading NLTK stopwords...")
    nltk.download('stopwords')

# --- 2. Define the Model Class ---
# This MUST be the exact same class definition from fusion.ipynb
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
        return self.classifier(fused_features)

# --- 3. Define Preprocessing Functions ---
def preprocess_text(text):
    """Cleans and preprocesses raw text."""
    stop_words = set(stopwords.words('english'))
    text = text.lower()
    text = re.sub(r'[^\w\s]', '', text) # Remove punctuation
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

def preprocess_image(image_path):
    """Loads and preprocesses a raw image file."""
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    image = Image.open(image_path).convert('RGB')
    return transform(image).unsqueeze(0) # Add batch dimension

# --- 4. Define Feature Extraction Functions ---
def extract_features(image_path, text, resnet_model, bert_model, bert_tokenizer, device):
    """Extracts features from raw image and text."""
    
    # Image features
    image_tensor = preprocess_image(image_path).to(device)
    with torch.no_grad():
        image_features = resnet_model(image_tensor) 
    
    # Text features
    cleaned_text = preprocess_text(text)
    inputs = bert_tokenizer(cleaned_text, return_tensors='pt', truncation=True, padding=True, max_length=128).to(device)
    with torch.no_grad():
        outputs = bert_model(**inputs)
        text_features = outputs.last_hidden_state[:, 0, :]
        
    return image_features, text_features

# --- 5. Main Prediction Function ---
def predict(image_path, text, fusion_model, resnet_model, bert_model, bert_tokenizer, device):
    """Performs a full prediction."""
    
    fusion_model.eval()
    resnet_model.eval()
    bert_model.eval()
    
    print(f"Input text: '{text}'")
    print(f"Input image: '{image_path}'\n")
    
    print("Extracting features...")
    img_features, txt_features = extract_features(image_path, text, resnet_model, bert_model, bert_tokenizer, device)
    
    print("Making prediction...")
    with torch.no_grad():
        outputs = fusion_model(img_features, txt_features)
        
    probabilities = torch.softmax(outputs, dim=1)
    confidence, predicted_idx = torch.max(probabilities, 1)
    
    class_map = {0: 'negative', 1: 'neutral', 2: 'positive'}
    prediction = class_map[predicted_idx.item()]
    
    return prediction, confidence.item()

# --- 6. Run the Test ---
if __name__ == "__main__":
    
    # --- Configuration ---
    # 
    # <<< 🛑 CHANGE THIS LINE 🛑 >>>
    SAMPLE_IMAGE_PATH = "memotion_dataset_7k/images/image_1.jpg" 
    #
    #
    SAMPLE_TEXT = "when you realize your code finally works"
    MODEL_PATH = "best_fusion_model.pth"
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    print(f"Using device: {DEVICE}")

    # --- Load all models ---
    print("Loading models...")
    
    try:
        # 1. Load Fusion Model
        fusion_model = MemeFusionModel().to(DEVICE)
        fusion_model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        
        # 2. Load ResNet (Image) Model
        resnet_model = resnet18(weights=ResNet18_Weights.DEFAULT)
        resnet_model = nn.Sequential(*list(resnet_model.children())[:-1], nn.Flatten()).to(DEVICE)
        
        # 3. Load BERT (Text) Model
        bert_tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        bert_model = BertModel.from_pretrained('bert-base-uncased').to(DEVICE)
        
        print("✅ All models loaded.\n")
        
        # --- Run prediction ---
        prediction, confidence = predict(
            SAMPLE_IMAGE_PATH,
            SAMPLE_TEXT,
            fusion_model,
            resnet_model,
            bert_model,
            bert_tokenizer,
            DEVICE
        )
        print(f"\n--- Result ---")
        print(f"Prediction: {prediction}")
        print(f"Confidence: {confidence:.2%}")
        
    except FileNotFoundError as e:
        print(f"\n❌ ERROR: File not found. {e}")
        print(f"Make sure '{MODEL_PATH}' and '{SAMPLE_IMAGE_PATH}' exist.")
    except Exception as e:
        print(f"\n❌ An error occurred: {e}")