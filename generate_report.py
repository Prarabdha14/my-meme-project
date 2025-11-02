import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import pickle
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import warnings
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

# Suppress warnings
warnings.filterwarnings('ignore')

# --- 1. Define Model and Dataset Classes ---
# (Must be identical to your training script)

class MemeDataset(Dataset):
    def __init__(self, features):
        self.features = features
        self.label_map = {'negative': 0, 'neutral': 1, 'positive': 2}
    def __len__(self):
        return len(self.features)
    def __getitem__(self, idx):
        sample = self.features[idx]
        image_features = sample['image_features']
        text_features = sample['text_features']
        label = torch.tensor(self.label_map[sample['label']])
        return image_features, text_features, label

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
        return self.classifier(fused_features) # In app.py we will also return 'gate'

# --- 2. Main execution ---
if __name__ == "__main__":
    print("Loading data...")
    # Load features
    with open('memotion_dataset_7k/extracted_features.pkl', 'rb') as f:
        features = pickle.load(f)
    
    # Apply label merging
    label_mapping = {
        'very_positive': 'positive', 'positive': 'positive',
        'neutral': 'neutral',
        'negative': 'negative', 'very_negative': 'negative'
    }
    for sample in features:
        sample['label'] = label_mapping[sample['label']]
    
    # Split data (use the same random_state to get the same test set)
    train_features, val_features = train_test_split(features, test_size=0.2, random_state=42)
    
    # Create dataloader for the validation set
    val_dataset = MemeDataset(val_features)
    val_loader = DataLoader(val_dataset, batch_size=32)
    
    print("Loading model...")
    # Load the trained model
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MemeFusionModel().to(DEVICE)
    model.load_state_dict(torch.load("best_fusion_model.pth", map_location=DEVICE))
    model.eval()

    # --- 3. Run predictions on the test set ---
    print("Running predictions on test set...")
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for img_features, text_features, labels in val_loader:
            img_features, text_features, labels = img_features.to(DEVICE), text_features.to(DEVICE), labels.to(DEVICE)
            
            outputs = model(img_features, text_features)
            _, predicted = outputs.max(1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # --- 4. Generate and print the report ---
    class_names = ['negative', 'neutral', 'positive']
    report = classification_report(all_labels, all_preds, target_names=class_names)
    
    print("\n--- Classification Report ---")
    print("COPY THIS TEXT FOR APP.PY:")
    print("---------------------------------")
    print(report)
    print("---------------------------------")

    # --- 5. Generate and save the confusion matrix ---
    cm = confusion_matrix(all_labels, all_preds)
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm_df, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.savefig('confusion_matrix.png')
    
    print(f"\n✅ Successfully saved 'confusion_matrix.png'")