import streamlit as st
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from tensorflow.keras.models import load_model

# LOAD SAVED MODELS
@st.cache_resource
def load_emotion_models():
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained("tokenizer_emotion_detection")
    # Load DistilBERT
    bert_model = AutoModel.from_pretrained("bert_model_emotion_detection")
    # Load predictive neural network
    model_nn = load_model( "model_emotion_detection.keras" )
    # Use CPU
    device = torch.device("cpu")
    bert_model.to(device)
    bert_model.eval()

    return tokenizer, bert_model, model_nn, device

tokenizer, bert_model, model_nn, device = load_emotion_models()

# EMOTION LABELS

emotion_labels = {
    0: "anger",
    1: "fear",
    2: "joy",
    3: "love",
    4: "sad",
    5: "suprise"
}
# FUNCTION TO CREATE BERT EMBEDDING

def get_bert_embedding(text):

    # Tokenize exactly as during training
    encodings = tokenizer( [text], return_tensors="pt", padding=True, truncation=True, max_length=32)
    # Move tensors to CPU
    encodings = {
        key: value.to(device)
        for key, value in encodings.items()
    }
    # Generate BERT embedding
    with torch.no_grad():
        outputs = bert_model(**encodings)
        # Take CLS token
        cls_embedding = outputs.last_hidden_state[:, 0, :]
    # Convert to NumPy
    embedding = cls_embedding.cpu().numpy()
    return embedding
# PREDICTION FUNCTION

def predict_emotion(text):
    # Generate DistilBERT embedding
    embedding = get_bert_embedding(text)
    # Predict using trained neural network
    prediction = model_nn.predict(embedding, verbose=0)
    # Get predicted class
    predicted_class = np.argmax(prediction, axis=1)[0]
    # Get confidence
    confidence = prediction[0][predicted_class]
    # Convert class number to emotion
    emotion = emotion_labels[predicted_class]
    return emotion, confidence

# STREAMLIT INTERFACE

st.set_page_config(page_title="Emotion Detection System",page_icon="🧠",layout="centered")
st.title("🧠 Emotion Detection System")

st.write(
    "Enter a sentence below and the system will predict "
    "the detected emotion."
)

text = st.text_area(
    "Enter your statement to analyze:",
    placeholder="Enter your sentence here..."
)

if st.button("Detect Emotion"):
    if text.strip() == "":
        st.warning("Please enter a sentence.")
    else:
        emotion, confidence = predict_emotion(text)
        st.success(f"Detected Emotion: **{emotion}**")
        st.info(
            f"Confidence: **{confidence * 100:.2f}%**"
        )