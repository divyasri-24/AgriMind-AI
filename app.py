import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import requests
import html

st.set_page_config(
    page_title="AgriMind | Smart Farming",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = Path(__file__).parent / "crop_model.pkl"

@st.cache_resource
def load_crop_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

try:
    crop_model = load_crop_model()
    model_error = None
except Exception as exc:
    crop_model = None
    model_error = str(exc)

DISEASE_MODEL_PATH = Path(__file__).parent / "models" / "plant_disease_model.keras"
DISEASE_LABELS_PATH = Path(__file__).parent / "models" / "disease_labels.pkl"

@st.cache_resource
def load_disease_model():
    import pickle
    import tensorflow as tf

    model = tf.keras.models.load_model(DISEASE_MODEL_PATH)

    with open(DISEASE_LABELS_PATH, "rb") as file:
        label_encoder = pickle.load(file)

    return model, label_encoder

PAGES = [
    "Home", "Crop Recommendation", "Plant Disease Detection",
    "Irrigation Management", "Fertilizer Recommendation",
    "About", "Contact",
]
ICONS = {
    "Home": "⌂",
    "Crop Recommendation": "🌱",
    "Plant Disease Detection": "🛡️",
    "Irrigation Management": "💧",
    "Fertilizer Recommendation": "🧪",
    "About": "ⓘ",
    "Contact": "✉️",
}

if "page" not in st.session_state:
    st.session_state.page = "Home"
if "location" not in st.session_state:
    st.session_state.location = "Ongole, Andhra Pradesh"

def go_to(page):
    st.session_state.page = page

@st.cache_data(ttl=1800, show_spinner=False)
def get_weather(place):
    """Resolve a typed town/city and fetch current weather from Open-Meteo."""
    geo = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": place, "count": 1, "language": "en", "format": "json"},
        timeout=8,
    )
    geo.raise_for_status()
    results = geo.json().get("results", [])
    if not results:
        return None
    item = results[0]
    weather = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": item["latitude"],
            "longitude": item["longitude"],
            "current": "temperature_2m,relative_humidity_2m,precipitation,weather_code",
            "timezone": "auto",
        },
        timeout=8,
    )
    weather.raise_for_status()
    return item, weather.json().get("current", {})

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Playfair+Display:ital,wght@1,600&display=swap');
:root{--forest:#064b2c;--deep:#04351f;--green:#168047;--cream:#f5f7e9;--ink:#123b27}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:linear-gradient(135deg,#f8f9ed 0%,#e9f2df 55%,#dcebd5 100%);color:var(--ink)}
[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:1.25rem;padding-bottom:2rem;max-width:1600px}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#034326 0%,#0b5b35 75%,#064126 100%)}
[data-testid="stSidebar"] *{color:#f6fff2}
.brand{text-align:center;padding:12px 4px 24px;border-bottom:1px solid #ffffff30;margin-bottom:20px}
.brand-icon{font-size:48px;line-height:1.2}
.brand-name{font-size:31px;font-weight:800;letter-spacing:-1px}
.brand-tag{font-size:14px;line-height:1.45;opacity:.9}
.sidebar-note{font-family:'Playfair Display',serif;font-style:italic;text-align:center;font-size:19px;margin-top:42px;line-height:1.35}
.top-pill{background:#ffffffd9;border:1px solid #e4eadc;border-radius:30px;padding:10px 16px;color:#214a32;font-size:14px}
.hero{min-height:390px;border-radius:28px;padding:42px 44px;display:flex;flex-direction:column;justify-content:center;color:#103d26;background:linear-gradient(90deg,rgba(247,249,233,.97) 0%,rgba(247,249,233,.88) 40%,rgba(247,249,233,.03) 100%),url('https://images.unsplash.com/photo-1500382017468-9049fed747ef?auto=format&fit=crop&w=1900&q=90') center/cover;box-shadow:0 12px 35px #1c462a20;margin:12px 0 22px}
.hero-kicker{font-family:'Playfair Display',serif;font-size:32px;font-style:italic;margin:0}
.hero h1{font-size:clamp(44px,5vw,70px);line-height:1;margin:0 0 14px;font-weight:800;letter-spacing:-2px;color:#064326}
.hero h3{font-size:23px;margin:0 0 10px;color:#174b2d}
.hero p{font-size:17px;max-width:520px;line-height:1.6;margin:0 0 22px}
.section-title{color:#123f29;font-size:26px;font-weight:800;margin:16px 0}
.feature-card{background:#ffffffdf;border:1px solid #e4eadf;border-radius:22px;padding:18px 16px;min-height:145px;box-shadow:0 7px 20px #1f412915}
.feature-icon{font-size:32px;margin-bottom:7px}
.feature-title{color:#143e29;font-weight:800;font-size:16px}
.feature-desc{color:#617365;font-size:13px;margin-top:5px}
.info-panel{background:#ffffffdf;border:1px solid #e3eadf;border-radius:24px;padding:24px;box-shadow:0 8px 22px #1f412912}
.small-muted{color:#65776a;font-size:14px}
div.stButton>button{background:#07552f;color:white;border:0;border-radius:14px;padding:.65rem 1rem;font-weight:700;min-height:44px}
div.stButton>button:hover{background:#168047;color:white;border:0}
div[data-testid="stTextInput"] input,div[data-testid="stNumberInput"] input{border-radius:13px}
h1,h2,h3{color:#123f29}
.crop-banner{border-radius:24px;padding:25px 30px;background:linear-gradient(110deg,#f1f6dc,#d8e9c5);border:1px solid #d1e1c4;margin:12px 0 18px}
.result-box{background:linear-gradient(145deg,#07552f,#043820);color:#fff;border-radius:22px;padding:20px 18px;text-align:center;font-size:20px;font-weight:800;box-shadow:0 10px 24px #063b2528;margin-top:14px}
.crop-result-name{background:#f1f7e9;border:1px solid #d8e8cc;border-radius:16px;padding:18px 12px;margin-top:10px;text-align:center;color:#07512e;font-size:27px;font-weight:800;letter-spacing:.2px}
.crop-result-hint{color:#637766;font-size:13px;text-align:center;margin-top:9px}
.crop-visual{background:linear-gradient(145deg,#f3f8e9,#e0efcf);border:1px solid #d8e7ce;border-radius:25px;padding:18px;box-shadow:0 10px 25px #1f412912}
div[data-testid="stMetric"]{background:#ffffffc9;padding:14px;border-radius:16px;border:1px solid #e4eadf}
hr{border-color:#dce7d8}

/* Crop form readability fixes */
div[data-testid="stNumberInput"] label,
div[data-testid="stTextInput"] label,
div[data-testid="stSelectbox"] label,
div[data-testid="stSlider"] label,
div[data-testid="stWidgetLabel"] p,
.stForm label {
    color: #16452b !important;
    font-size: 15px !important;
    font-weight: 750 !important;
    opacity: 1 !important;
}
div[data-testid="stNumberInput"] input {
    background: #ffffff !important;
    color: #173d29 !important;
    -webkit-text-fill-color: #173d29 !important;
    border: 1.5px solid #c8dcc4 !important;
    border-radius: 12px !important;
    min-height: 46px !important;
    font-size: 16px !important;
    font-weight: 650 !important;
}
div[data-testid="stNumberInput"] [data-testid="stInputRoot"] {
    background: #ffffff !important;
    border: 1.5px solid #c8dcc4 !important;
    border-radius: 13px !important;
}
div[data-testid="stNumberInput"] button {
    background: #e9f3e3 !important;
    color: #07552f !important;
    border: 0 !important;
}
div[data-testid="stForm"] {
    background: linear-gradient(145deg,#fbfdf5,#eff6e8);
    border: 1px solid #d6e5ce;
    border-radius: 22px;
    padding: 22px;
}
div[data-testid="stFormSubmitButton"] button {
    min-height: 54px !important;
    font-size: 17px !important;
    border-radius: 15px !important;
    background: linear-gradient(90deg,#168047,#07552f) !important;
}
.crop-form-heading {
    color:#10482b;
    font-size:19px;
    font-weight:800;
    margin:0 0 8px;
}
.crop-form-note {
    color:#637766;
    font-size:13px;
    margin:0 0 16px;
}
.crop-visual {
    background:linear-gradient(145deg,#f4f9e9,#e2efd5);
    border:1px solid #d5e5cb;
    border-radius:26px;
    padding:16px;
    box-shadow:0 10px 25px #1f412912;
}

</style>
""", unsafe_allow_html=True)

# Sidebar navigation
with st.sidebar:
    st.markdown("""
    <div class="brand">
      <div class="brand-icon">🌱</div>
      <div class="brand-name">AgriMind</div>
      <div class="brand-tag">Smart Farming<br>with AI</div>
    </div>
    """, unsafe_allow_html=True)
    for item in PAGES:
        active = st.session_state.page == item
        if st.button(f"{'●' if active else ICONS[item]}   {item}", key=f"nav_{item}", use_container_width=True):
            go_to(item)
            st.rerun()
    st.markdown('<div class="sidebar-note">Grow Smart...<br>Farm Better...</div>', unsafe_allow_html=True)

# Top bar: functional search and editable location/weather
search_col, location_col = st.columns([1.5, 1])
with search_col:
    search_value = st.text_input(
        "Search for features...",
        placeholder="⌕  Search for features...",
        label_visibility="collapsed",
        key="feature_search",
    )
    if search_value.strip():
        matches = [p for p in PAGES if search_value.lower() in p.lower()]
        if matches:
            st.caption("Search results: " + " · ".join(matches))
            result_cols = st.columns(min(4, len(matches)))
            for col, match in zip(result_cols, matches):
                with col:
                    if st.button(f"Open {match}", key=f"search_{match}"):
                        go_to(match)
                        st.rerun()
        else:
            st.caption("No matching feature. Try Crop, Disease, Irrigation, Fertilizer, About or Contact.")
with location_col:
    loc_a, loc_b = st.columns([2, 1])
    with loc_a:
        entered_location = st.text_input(
            "Location",
            value=st.session_state.location,
            label_visibility="collapsed",
            placeholder="Enter city / town",
            key="location_input",
        )
    with loc_b:
        if st.button("☀️ Weather", use_container_width=True):
            st.session_state.location = entered_location.strip() or "Ongole, Andhra Pradesh"
            try:
                data = get_weather(st.session_state.location)
                if data:
                    place, current = data
                    st.session_state.weather_result = (
                        f"{current.get('temperature_2m', '—')}°C · "
                        f"Humidity {current.get('relative_humidity_2m', '—')}% · "
                        f"{place.get('name', st.session_state.location)}, {place.get('country', '')}"
                    )
                else:
                    st.session_state.weather_result = "Location not found. Enter a city or town name."
            except Exception:
                st.session_state.weather_result = "Weather service unavailable. Check your internet connection."
    if st.session_state.get("weather_result"):
        st.caption("📍 " + st.session_state.weather_result)

page = st.session_state.page

# HOME
if page == "Home":
    st.markdown("""
    <section class="hero">
      <p class="hero-kicker">Welcome to</p>
      <h1>AgriMind 🌿</h1>
      <h3>Your AI-Powered Farming Assistant</h3>
      <p>Get expert advice for healthier crops,<br>higher yield and a greener tomorrow.</p>
    </section>
    """, unsafe_allow_html=True)
    if st.button("Explore Features  →", key="hero_explore"):
        go_to("Crop Recommendation")
        st.rerun()
    st.markdown('<div class="section-title">Explore AgriMind Features</div>', unsafe_allow_html=True)
    cards = [
        ("🌱", "Crop Recommendation", "Find the best crop for your soil."),
        ("🛡️", "Plant Disease Detection", "Identify diseases early."),
        ("💧", "Irrigation Management", "Use water wisely."),
        ("🧪", "Fertilizer Recommendation", "Boost soil fertility."),
    ]
    cols = st.columns(4)
    for col, (icon, title, desc) in zip(cols, cards):
        with col:
            st.markdown(
                f'<div class="feature-card"><div class="feature-icon">{icon}</div>'
                f'<div class="feature-title">{title}</div><div class="feature-desc">{desc}</div></div>',
                unsafe_allow_html=True,
            )
            if st.button("Open feature →", key=f"home_{title}", use_container_width=True):
                go_to(title)
                st.rerun()
    st.write("")
    about_col, feature_col, image_col = st.columns([1.15, 1, 1.15])
    with about_col:
        st.markdown("""
        <div class="info-panel">
          <h3>🌿 About AgriMind</h3>
          <p>AgriMind is an AI-powered agricultural assistant that helps farmers make smart decisions for better crop health and productivity.</p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Learn More →", key="learn_about"):
            go_to("About")
            st.rerun()
    with feature_col:
        st.markdown("""
        <div class="info-panel">
          <h3>Key Features</h3>
          <p>✅ Crop Recommendation</p><p>✅ Plant Disease Detection</p>
          <p>✅ Irrigation Management</p><p>✅ Fertilizer Recommendation</p>
        </div>
        """, unsafe_allow_html=True)
    with image_col:
        st.image(
            "https://images.unsplash.com/photo-1500937386664-56d1dfef3854?auto=format&fit=crop&w=1000&q=85",
            use_container_width=True,
        )
    st.markdown("<p style='text-align:center;color:#55715d;margin-top:28px'>🌱 AgriMind　•　Smart Farming for a Sustainable Future 🌱</p>", unsafe_allow_html=True)

# CROP RECOMMENDATION
elif page == "Crop Recommendation":
    st.markdown("""
    <div class="crop-banner">
      <h1>🌱 Crop Recommendation</h1>
      <h3>Enter soil and weather details to get the most suitable crop.</h3>
      <p><i>“Smart Choice... for a Greener Tomorrow”</i></p>
    </div>
    """, unsafe_allow_html=True)

    # Keep the most recent prediction across Streamlit reruns.
    if "crop_prediction_result" not in st.session_state:
        st.session_state.crop_prediction_result = None
    if "crop_prediction_error" not in st.session_state:
        st.session_state.crop_prediction_error = None

    if crop_model is None:
        st.error("crop_model.pkl was not found or could not be loaded. Keep it in the same folder as this app.py.")
        if model_error:
            st.caption(model_error)
    else:
        form_col, result_col = st.columns([1.18, .82], gap="large")
        with form_col:
            st.markdown(
                '<div class="crop-form-heading">🧪 Soil & Weather Details</div>'
                '<div class="crop-form-note">Change the values whenever you want and press Recommend Crop again. '
                'Each submission runs a fresh prediction.</div>',
                unsafe_allow_html=True,
            )
            with st.form("crop_form", clear_on_submit=False):
                c1, c2 = st.columns(2, gap="medium")
                with c1:
                    nitrogen = st.number_input("🟤 Nitrogen (N) · mg/kg", min_value=0.0, value=50.0, help="Nitrogen content in the soil.", key="crop_n")
                    phosphorus = st.number_input("🌱 Phosphorus (P) · mg/kg", min_value=0.0, value=50.0, help="Phosphorus content in the soil.", key="crop_p")
                    potassium = st.number_input("🪴 Potassium (K) · mg/kg", min_value=0.0, value=50.0, help="Potassium content in the soil.", key="crop_k")
                    ph = st.number_input("💧 Soil pH", min_value=0.0, max_value=14.0, value=6.5, help="Soil acidity or alkalinity.", key="crop_ph")
                with c2:
                    rainfall = st.number_input("🌧️ Rainfall · mm", min_value=0.0, value=100.0, help="Expected rainfall in millimetres.", key="crop_rainfall")
                    temperature = st.number_input("🌡️ Temperature · °C", value=25.0, help="Average temperature in Celsius.", key="crop_temperature")
                    humidity = st.number_input("💦 Humidity · %", min_value=0.0, max_value=100.0, value=70.0, help="Relative humidity percentage.", key="crop_humidity")
                submitted = st.form_submit_button("🌱  RECOMMEND CROP  →", use_container_width=True)

            if submitted:
                input_data = pd.DataFrame([[
                    nitrogen, phosphorus, potassium, temperature, humidity, ph, rainfall
                ]], columns=["N", "P", "K", "temperature", "humidity", "ph", "rainfall"])
                try:
                    prediction = crop_model.predict(input_data)
                    st.session_state.crop_prediction_result = str(prediction[0]).replace("_", " ").title()
                    st.session_state.crop_prediction_error = None
                    st.session_state.crop_prediction_inputs = {
                        "N": nitrogen, "P": phosphorus, "K": potassium,
                        "Temperature": temperature, "Humidity": humidity,
                        "pH": ph, "Rainfall": rainfall,
                    }
                except Exception as exc:
                    st.session_state.crop_prediction_result = None
                    st.session_state.crop_prediction_error = str(exc)

        with result_col:
            st.markdown('<div class="crop-visual">', unsafe_allow_html=True)
            st.image(
                "https://images.unsplash.com/photo-1501004318641-b39e6451bec6?auto=format&fit=crop&w=1000&q=90",
                use_container_width=True,
                caption="Healthy green plants — growing a better harvest",
            )
            st.markdown(
                '<div class="result-box">🌿 &nbsp; Recommended Crop</div>',
                unsafe_allow_html=True,
            )
            if st.session_state.crop_prediction_error:
                st.error("Prediction failed: " + st.session_state.crop_prediction_error)
            elif st.session_state.crop_prediction_result:
                crop_name = html.escape(st.session_state.crop_prediction_result)
                st.markdown(
                    f'<div class="crop-result-name">🌱 &nbsp; {crop_name}</div>'
                    '<div class="crop-result-hint">Latest recommendation based on your latest submitted values.</div>',
                    unsafe_allow_html=True,
                )
                with st.expander("See values used for this recommendation"):
                    st.json(st.session_state.get("crop_prediction_inputs", {}))
            else:
                st.markdown(
                    '<div class="crop-result-name">Your crop will appear here</div>'
                    '<div class="crop-result-hint">Enter your values and press Recommend Crop.</div>',
                    unsafe_allow_html=True,
                )
            st.markdown('</div>', unsafe_allow_html=True)

# PLANT DISEASE
elif page == "Plant Disease Detection":
    st.markdown('<div class="section-title">🛡️ Plant Disease Detection</div>', unsafe_allow_html=True)
    st.markdown('<div class="small-muted">Upload a clear leaf photo for disease analysis.</div>', unsafe_allow_html=True)
    left, right = st.columns([1, 1])
    with left:
        uploaded_file = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png"])
        if uploaded_file:
            st.image(uploaded_file, caption="Uploaded leaf image", use_container_width=True)
            if st.button("Analyse Leaf"):
                try:
                    import numpy as np
                    from PIL import Image
                    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

                    uploaded_file.seek(0)
                    image = Image.open(uploaded_file).convert("RGB")
                    image = image.resize((160, 160))

                    image_array = np.array(image, dtype=np.float32)
                    image_array = preprocess_input(image_array)
                    image_array = np.expand_dims(image_array, axis=0)

                    disease_model, label_encoder = load_disease_model()
                    prediction = disease_model.predict(image_array, verbose=0)[0]

                    idx = int(np.argmax(prediction))
                    disease_name = label_encoder.inverse_transform([idx])[0]
                    confidence = float(prediction[idx]) * 100

                    st.success(f"Detected Disease: {disease_name}")
                    st.metric("Confidence", f"{confidence:.2f}%")

                except Exception as exc:
                    st.error(f"Prediction Error: {exc}")

    with right:
        st.markdown('<div class="info-panel"><h3>🌿 Leaf Health Analysis</h3><p>Upload a clear image showing one leaf. A trained disease-classification model is required to produce a reliable diagnosis.</p></div>', unsafe_allow_html=True)
        

# IRRIGATION
elif page == "Irrigation Management":
    st.markdown('<div class="section-title">💧 Irrigation Management</div>', unsafe_allow_html=True)
    st.write("Check soil moisture and temperature for basic irrigation guidance.")
    c1, c2 = st.columns(2)
    with c1:
        soil_moisture = st.slider("Soil Moisture (%)", 0, 100, 50)
    with c2:
        temperature = st.number_input("Temperature (°C)", 0, 60, 30)
    if st.button("Check Irrigation →"):
        if soil_moisture < 30:
            st.warning("Soil moisture is low. Irrigation may be needed. Check crop type and field conditions.")
        elif soil_moisture < 60:
            st.info("Soil moisture is moderate. Monitor the field before irrigating.")
        else:
            st.success("Soil moisture is currently sufficient. Avoid unnecessary watering.")
    st.caption("Actual irrigation needs depend on crop, soil type, growth stage and local weather.")

# FERTILIZER
elif page == "Fertilizer Recommendation":
    st.markdown('<div class="section-title">🧪 Fertilizer Recommendation</div>', unsafe_allow_html=True)
    st.write("Enter nutrient values to view basic rule-based guidance.")
    c1, c2 = st.columns(2)
    with c1:
        crop = st.selectbox("Select Crop", ["Rice", "Wheat", "Maize", "Cotton", "Tomato", "Chilli"])
        nitrogen = st.number_input("Nitrogen (N)", 0, 200, 50)
    with c2:
        phosphorus = st.number_input("Phosphorus (P)", 0, 200, 40)
        potassium = st.number_input("Potassium (K)", 0, 200, 40)
    if st.button("Get Fertilizer Guidance →"):
        st.markdown('<div class="info-panel"><h3>Recommendation Result</h3></div>', unsafe_allow_html=True)
        st.write("Selected crop:", crop)
        if nitrogen < 40:
            st.warning("Nitrogen is low by this demo threshold. Urea may be considered after confirming with a soil test.")
        else:
            st.success("Nitrogen is above this demo threshold.")
        if phosphorus < 30:
            st.warning("Phosphorus is low by this demo threshold. DAP or SSP may be considered after soil-test confirmation.")
        else:
            st.success("Phosphorus is above this demo threshold.")
        if potassium < 30:
            st.warning("Potassium is low by this demo threshold. MOP may be considered after soil-test confirmation.")
        else:
            st.success("Potassium is above this demo threshold.")
        st.info("These are illustrative thresholds, not crop-specific agronomic prescriptions. Confirm fertilizer needs with a soil test and local agricultural expert.")

# ABOUT
elif page == "About":
    st.markdown('<div class="section-title">🌿 About AgriMind</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-panel">
      <h3>Smart Farming with AI</h3>
      <p>AgriMind brings useful farming tools together in one simple interface. The crop recommendation page uses your existing trained machine-learning model.</p>
      <p>Plant disease detection requires a trained image-classification model. Irrigation and fertilizer pages currently use simple demonstration rules.</p>
      <p>Our goal is to support practical, sustainable and data-informed farming.</p>
    </div>
    """, unsafe_allow_html=True)

# CONTACT
elif page == "Contact":
    st.markdown('<div class="section-title">✉️ Contact AgriMind</div>', unsafe_allow_html=True)
    st.markdown('<div class="info-panel">Have a question or suggestion? Send a message using the form below.</div>', unsafe_allow_html=True)
    with st.form("contact_form"):
        name = st.text_input("Your Name")
        email = st.text_input("Email Address")
        message = st.text_area("Your Message")
        send = st.form_submit_button("Submit Message")
    if send:
        if not name.strip() or not email.strip() or not message.strip():
            st.error("Please fill in all fields.")
        elif "@" not in email or "." not in email:
            st.error("Please enter a valid email address.")
        else:
            st.success("Thank you! Your message is validated. To deliver messages to an inbox, connect an email service/backend.")
