import streamlit as st
import pandas as pd
import joblib

model = joblib.load("crop_model.pkl")

st.set_page_config(
    page_title="AgriMind",
    page_icon="🌱"
)

st.title("🌱 AgriMind")
st.subheader("AI-Based Smart Farming System")

st.write(
    "Welcome to AgriMind Smart Farming Assistant"
)

st.sidebar.title("Navigation")

option = st.sidebar.selectbox(
    "Select Feature",
    [
        "Home",
        "Crop Recommendation",
        "Plant Disease Detection",
        "Irrigation Management",
        "Fertilizer Recommendation"
    ]
)

if option == "Home":
    st.write("Welcome to Smart Farming!")

elif option == "Crop Recommendation":
    st.header("🌾 Crop Recommendation")

    st.write("Enter soil and weather details")

    nitrogen = st.number_input("Nitrogen (N)", min_value=0)
    phosphorus = st.number_input("Phosphorus (P)", min_value=0)
    potassium = st.number_input("Potassium (K)", min_value=0)
    temperature = st.number_input("Temperature (°C)")
    humidity = st.number_input("Humidity (%)")
    ph = st.number_input("Soil pH", min_value=0.0, max_value=14.0)
    rainfall = st.number_input("Rainfall (mm)", min_value=0.0)

if st.button("Recommed Crop"):
    input_data = pd.DataFrame([[
        nitrogen,
        phosphorus,
        potassium,
        temperature,
        humidity,
        ph,
        rainfall
    ]], columns=[
        "N", "P", "K", "temperature",
        "humidity", "ph", "rainfall"
    ])

    prediction = model.predict(input_data)

    st.success("Recommended Crop: " + str(prediction[0]))

elif option == "Plant Disease Detection":
    st.header("🌿 Plant Disease Detection")

    st.write("Upload a plant leaf image")

    uploaded_file = st.file_uploader(
        "Choose a leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        st.image(uploaded_file, caption="Uploaded Leaf")

        if st.button("Detect Disease"):
            st.success("Image uploaded successfully!")

elif option == "Irrigation Management":
    st.header("💧 Irrigation Management")

    st.write("Check your field irrigation requirements")

    soil_moisture = st.slider(
        "Soil Moisture (%)",
        min_value=0,
        max_value=100,
        value=50
    )

    temperature = st.number_input(
        "Temperature (°C)",
        min_value=0,
        max_value=60,
        value=30
    )

    if st.button("Check Irrigation"):
        if soil_moisture < 30:
            st.warning("Soil is dry. Irrigation may be needed.")
        elif soil_moisture < 60:
            st.info("Soil moisture is moderate. Monitor the field.")
        else:
            st.success("Soil moisture is sufficient.")

elif option == "Fertilizer Recommendation":
    st.header("🌱 Fertilizer Recommendation")

    st.write("Enter your soil nutrient details")

    crop = st.selectbox(
        "Select Crop",
        ["Rice", "Wheat", "Maize", "Cotton", "Tomato", "Chilli"]
    )

    nitrogen = st.number_input("Nitrogen (N)", 0, 200, 50)
    phosphorus = st.number_input("Phosphorus (P)", 0, 200, 40)
    potassium = st.number_input("Potassium (K)", 0, 200, 40)

    if st.button("Get Fertilizer Recommendation"):

        st.subheader("Recommendation Result")
        st.write("Selected Crop:", crop)

        if nitrogen < 40:
            st.warning("Nitrogen is low. Urea may be considered.")
        else:
            st.success("Nitrogen is not low by this demo rule.")

        if phosphorus < 30:
            st.warning("Phosphorus is low. DAP or SSP may be considered.")
        else:
            st.success("Phosphorus is not low by this demo rule.")

        if potassium < 30:
            st.warning("Potassium is low. MOP may be considered.")
        else:
            st.success("Potassium is not low by this demo rule.")

        st.info("Confirm fertilizer requirements using a soil test and local agricultural advice.")