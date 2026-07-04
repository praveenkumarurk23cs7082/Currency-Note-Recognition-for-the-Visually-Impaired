import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps, ImageFilter
from gtts import gTTS
import os
import time
import base64
import json

# --- PAGE CONFIG ---
st.set_page_config(page_title="Currency Note Detection system for visually impaired people", page_icon="💰", layout="wide")

# --- PREMIUM STYLE ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;700;900&display=swap');
.stApp { background-color: #050510; color: #ffffff; font-family: 'Poppins', sans-serif; }
h1 { color: #00ffcc; font-weight: 900; text-align: center; font-size: 3.5rem; text-shadow: 0 0 20px #00ffcc55; margin-top: -30px; }
.stButton>button { 
    background: linear-gradient(45deg, #00ffcc, #0088ff); 
    color: white; border: none; font-weight: 700; border-radius: 15px;
    height: 5rem; font-size: 1.5rem; transition: 0.3s;
}
.stButton>button:hover { transform: scale(1.02); box-shadow: 0 0 20px #00ffcc88; }
.result-box {
    background: rgba(255, 255, 255, 0.05); padding: 30px; border-radius: 20px;
    border: 1px solid rgba(0, 255, 204, 0.3); text-align: center;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<h1>Currency Note Detection system for visually impaired people</h1>', unsafe_allow_html=True)

# --- CLASS SYNC ---
@st.cache_resource
def get_classes():
    try:
        with open("class_indices.json", "r") as f:
            d = json.load(f)
            return [k for k, v in sorted(d.items(), key=lambda item: item[1])]
    except:
        return ['Background', 'Rs.10', 'Rs.100', 'Rs.20', 'Rs.200', 'Rs.2000', 'Rs.50', 'Rs.500']

CLASSES = get_classes()

# --- MODEL LOADING (Prioritized) ---
@st.cache_resource
def load_best_model():
    candidates = [
        "ultimate_currency_model.keras",
        "currency_model_hybrid.keras", 
        "currency_model_v3.h5",
        "currency_model_robust.keras",
        "currency_detector.h5"
    ]
    
    for model_path in candidates:
        if os.path.exists(model_path):
            try:
                m = tf.keras.models.load_model(model_path, compile=False)
                # Auto-detect if it was MobileNet (ultimate/robust) or Rescale (v3/hybrid)
                mode = 'mobilenet' if ('ultimate' in model_path or 'robust' in model_path) else 'rescale'
                return m, model_path, mode
            except: continue
    return None, None, None

model, model_name, prep_mode = load_best_model()

if not model:
    st.error("⚠️ No AI Model found. Please run 'ultimate_train.py' first.")
    st.stop()
else:
    st.sidebar.success(f"Loaded: {model_name}")
    st.sidebar.info(f"Mode: {prep_mode}")

# --- VOICE SYSTEM ---
def report(text):
    try:
        f = f"v_{int(time.time()*1000)}.mp3"
        gTTS(text=text, lang='en').save(f)
        with open(f, "rb") as a: b64 = base64.b64encode(a.read()).decode()
        st.markdown(f'<audio autoplay><source src="data:audio/mp3;base64,{b64}"></audio>', unsafe_allow_html=True)
    except: pass

# --- PREPROCESSING ---
def preprocess(image, mode='rescale'):
    # Fix lighting automatically
    img = ImageOps.autocontrast(image)
    img = img.convert('RGB').resize((224, 224), Image.LANCZOS)
    arr = np.array(img).astype(np.float32)
    return (arr / 127.5) - 1.0 if mode == 'mobilenet' else arr / 255.0

# --- 8-ANGLE ROTATION SCANNING ---
def analyze(image):
    votes = np.zeros(len(CLASSES))
    angles = [0, 45, 90, 135, 180, 225, 270, 315]
    
    for angle in angles:
        img_rot = image.rotate(angle, expand=True)
        inp = np.expand_dims(preprocess(img_rot, prep_mode), 0)
        preds = model.predict(inp, verbose=0)[0]
        # Squaring emphasize confident predictions and filters noise
        votes += (preds ** 2) 
    
    idx = np.argmax(votes)
    # Average squared confidence
    confidence = (votes[idx] / len(angles)) ** 0.5 
    return CLASSES[idx], confidence

# --- UI LOGIC ---
st.info("👋 Point your camera at the note and capture.")
c1, c2 = st.columns([1, 1])

with c1:
    img_file = st.camera_input("CAPTURE CURRENCY")

if img_file:
    img = Image.open(img_file)
    with st.spinner("🔍 AI Scanning all 8 perspectives..."):
        label, score = analyze(img)
        
    with c2:
        st.markdown('<div class="result-box">', unsafe_allow_html=True)
        st.image(img, use_container_width=True)
        
        # Blind-friendly filtering
        if "background" in label.lower() or score < 0.35:
            st.warning("❓ UNKNOWN: Hold steady and try again.")
            report("I am not sure. Please move the note slightly and try again.")
        else:
            denom = label.replace("Rs.", "").strip()
            st.success(f"✅ DETECTED: {denom} Rupees")
            st.write(f"Confidence: {score:.2%}")
            
            # Voice announcement
            report(f"Detected {denom} rupees.")
            
            # Diagnostic Save
            os.makedirs("predicted_notes", exist_ok=True)
            img.save(f"predicted_notes/{label}_{int(time.time())}.jpg")
        st.markdown('</div>', unsafe_allow_html=True)

if 'init' not in st.session_state:
    report("Currency Reader Online. Ready for scanning.")
    st.session_state['init'] = True
