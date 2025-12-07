import streamlit as st
import tensorflow as tf
import numpy as np
import torch
from torchvision import transforms
import pickle
from pathlib import Path
from PIL import Image, ImageOps

def load_model():
    import_model_path = Path('ResNetModel.pkl')
    if import_model_path.is_file():
        print(f"Pre-trained Model Found at {import_model_path}")
        with open(import_model_path, 'rb') as import_model:
            model = torch.load(import_model, weights_only=False)
            print("Import complete")
            return model
    else:
        print(f"Error: No Model Found at {import_model_path}")
        return None


model = load_model()

st.write("""
         # ResNet Transfer Learning Bone Fracture Classifier
         """)

file = st.file_uploader("Please upload an x-ray image you would like to classify below:", type=["jpg"])

def process_and_predict(image_data, model):

    preprocess = transforms.Compose([
    transforms.Resize(224),   
    transforms.ToTensor(),      
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) 
    ])

    processed_image = preprocess(image_data).unsqueeze(0)

    prediction = model(processed_image)
    prediction = torch.round(torch.flatten(prediction)).to(torch.int32)

    return prediction

if file is None:
    st.text("No Image Detected")
else:
    image = Image.open(file)
    st.image(image)
    predictions = process_and_predict(image, model)
    class_names=["non-fracture", "fracture"]
    string = "This image is most likely a " + class_names[predictions]
    st.success(string)