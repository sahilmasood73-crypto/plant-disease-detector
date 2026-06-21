"""
Plant Disease Detector - Streamlit Web App

HOW TO RUN:
1. Make sure plant_disease_model.pth is in the SAME FOLDER as this file.
2. Install streamlit if you haven't: pip install streamlit
3. Run: streamlit run app.py
4. It opens in your browser automatically.
"""

import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

MODEL_PATH = "plant_disease_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.set_page_config(page_title="Plant Disease Detector", page_icon="🌿")

@st.cache_resource
def load_model():
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    class_names = checkpoint["class_names"]

    model = models.mobilenet_v2(weights=None)
    model.classifier[1] = nn.Linear(model.last_channel, len(class_names))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return model, class_names

model, class_names = load_model()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

st.title("🌿 Plant Disease Detector")
st.write("Upload a photo of a plant leaf and the model will predict the disease (or healthy).")

uploaded_file = st.file_uploader("Choose a leaf image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    img_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        top_prob, top_idx = torch.max(probabilities, dim=0)

    predicted_class = class_names[top_idx.item()]
    confidence = top_prob.item() * 100

    st.subheader("Prediction")
    st.write(f"**{predicted_class.replace('_', ' ')}**")
    st.write(f"Confidence: {confidence:.2f}%")

    with st.expander("See all class probabilities"):
        sorted_probs = sorted(zip(class_names, probabilities.tolist()), key=lambda x: x[1], reverse=True)
        for name, prob in sorted_probs:
            st.write(f"{name.replace('_', ' ')}: {prob*100:.2f}%")
