# plant-disease-detector
# 🌿 Plant Disease Detector

A deep learning web app that identifies plant diseases from leaf images. Upload a photo of a leaf and the model predicts the disease (or confirms the plant is healthy) with a confidence score.

🔗 **[Try the Live Demo](https://plant-disease-detector-dbqffopvb3xufxnjhmepjb.streamlit.app)**

## Demo

Upload an image → get an instant prediction with class probabilities for all 15 disease/health categories.

## How It Works

- **Model:** MobileNetV2 (transfer learning) fine-tuned on the [PlantVillage dataset](https://www.kaggle.com/datasets/emmarex/plantdisease)
- **Classes:** 15 categories covering Tomato, Potato, and Pepper Bell plants, including diseases like Early Blight, Late Blight, Target Spot, Leaf Mold, and healthy classes
- **Framework:** PyTorch for training, Streamlit for the web interface
- **Approach:** The pretrained MobileNetV2 backbone is frozen, and only a new classification head is trained — making training fast even on a CPU while still leveraging powerful pretrained image features

## Tech Stack

Python, PyTorch, Torchvision, Streamlit, PIL

## Project Structure

```
plant-disease-detector/
├── train.py     # Trains the model on the PlantVillage dataset
├── app.py       # Streamlit app for live predictions
└── README.md
```

## Running It Locally

1. Clone the repo:
   ```
   git clone https://github.com/sahilmasood73-crypto/plant-disease-detector.git
   cd plant-disease-detector
   ```

2. Install dependencies:
   ```
   pip install torch torchvision streamlit pillow
   ```

3. Train the model (or use a pretrained `.pth` file if provided):
   ```
   python train.py
   ```
   This expects a `data/train` and `data/val` folder structured by class, and saves the trained model as `plant_disease_model.pth`.

4. Run the app:
   ```
   streamlit run app.py
   ```

5. Open the local URL Streamlit prints (usually `http://localhost:8501`) and upload a leaf image.

## Model Performance

Trained using transfer learning on MobileNetV2 with data augmentation (random flips and rotations) to improve generalization on the validation set.

## Future Improvements

- Expand to more crop species and disease classes
- Add Grad-CAM visualization to show which part of the leaf influenced the prediction
- Deploy publicly via Streamlit Community Cloud

## Author

**Sahil Masood Khan**
B.Sc. Information Technology Student | Aspiring ML / Data Science Engineer
[GitHub](https://github.com/sahilmasood73-crypto)
