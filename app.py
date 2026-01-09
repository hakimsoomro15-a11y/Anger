# Universe Explorer App (Simplified, compilable version)
# Works with dummy datasets for testing

# Core libraries
import pandas as pd
import numpy as np

# ML
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# Interactive UI
import streamlit as st
import plotly.express as px

# ------------------------------
# Dummy datasets for testing
# ------------------------------

# Galaxy data
galaxy_data = pd.DataFrame({
    'brightness': np.random.randint(100, 1000, 100),
    'redshift': np.random.rand(100) * 5,
    'color_index': np.random.rand(100) * 2 - 0.5,
    'class_label': np.random.choice(['Spiral', 'Elliptical', 'Irregular'], 100)
})

# Asteroid data
asteroid_data = pd.DataFrame({
    'diameter': np.random.randint(10, 1000, 100),
    'velocity': np.random.rand(100) * 50,
    'orbit_eccentricity': np.random.rand(100),
    'hazard': np.random.choice([0, 1], 100)
})

# Exoplanet data
exoplanet_data = pd.DataFrame({
    'mass': np.random.rand(100) * 10,
    'radius': np.random.rand(100) * 2,
    'orbital_period': np.random.rand(100) * 500,
    'star_temp': np.random.randint(3000, 10000, 100),
    'habitability_score': np.random.rand(100) * 1
})

# ------------------------------
# ML Models (using dummy datasets)
# ------------------------------

# Galaxy classification
X_gal = galaxy_data[['brightness', 'redshift', 'color_index']]
y_gal = galaxy_data['class_label']
X_train_gal, X_test_gal, y_train_gal, y_test_gal = train_test_split(X_gal, y_gal, test_size=0.2, random_state=42)
scaler_gal = StandardScaler()
X_train_gal = scaler_gal.fit_transform(X_train_gal)
X_test_gal = scaler_gal.transform(X_test_gal)
rf_gal = RandomForestClassifier()
rf_gal.fit(X_train_gal, y_train_gal)

# Asteroid hazard
X_ast = asteroid_data[['diameter', 'velocity', 'orbit_eccentricity']]
y_ast = asteroid_data['hazard']
rf_ast = RandomForestClassifier()
rf_ast.fit(X_ast, y_ast)

# Exoplanet habitability
X_exo = exoplanet_data[['mass', 'radius', 'orbital_period', 'star_temp']]
y_exo = exoplanet_data['habitability_score']
from sklearn.linear_model import LinearRegression
model_exo = LinearRegression()
model_exo.fit(X_exo, y_exo)

# ------------------------------
# Streamlit App
# ------------------------------

st.set_page_config(page_title="Universe Explorer", layout="wide")
st.title("🌌 Universe Explorer")
st.sidebar.title("Select Task")

task = st.sidebar.selectbox("Choose a task:", ["Galaxy Classification", "Asteroid Analysis", "Exoplanet Prediction"])

# ------------------------------
# Galaxy Classification
# ------------------------------
if task == "Galaxy Classification":
    st.subheader("Galaxy Classification")
    brightness = st.slider("Brightness", 0, 1000, 500)
    redshift = st.slider("Redshift", 0.0, 5.0, 2.5)
    color_index = st.slider("Color Index", -0.5, 2.0, 0.75)
    
    features = scaler_gal.transform([[brightness, redshift, color_index]])
    prediction = rf_gal.predict(features)[0]
    st.success(f"Predicted Galaxy Type: **{prediction}**")
    
    fig = px.scatter(galaxy_data, x='redshift', y='brightness', color='class_label',
                     color_discrete_sequence=px.colors.qualitative.Dark24)
    st.plotly_chart(fig, use_container_width=True)

# ------------------------------
# Asteroid Analysis
# ------------------------------
elif task == "Asteroid Analysis":
    st.subheader("Asteroid Hazard Analysis")
    diameter = st.number_input("Diameter (m)", min_value=1, value=100)
    velocity = st.number_input("Velocity (km/s)", min_value=0.0, value=10.0)
    eccentricity = st.slider("Orbit Eccentricity", 0.0, 1.0, 0.5)
    
    prediction = rf_ast.predict([[diameter, velocity, eccentricity]])[0]
    risk = "Hazardous" if prediction == 1 else "Safe"
    st.success(f"Asteroid Risk: **{risk}**")

# ------------------------------
# Exoplanet Prediction
# ------------------------------
elif task == "Exoplanet Prediction":
    st.subheader("Exoplanet Habitability Prediction")
    mass = st.number_input("Mass (Earth Masses)", min_value=0.0, value=1.0)
    radius = st.number_input("Radius (Earth Radii)", min_value=0.0, value=1.0)
    orbital_period = st.number_input("Orbital Period (days)", min_value=0.1, value=365.0)
    star_temp = st.number_input("Host Star Temperature (K)", min_value=2000, value=5778)
    
    score = model_exo.predict([[mass, radius, orbital_period, star_temp]])[0]
    st.success(f"Predicted Habitability Score: **{score:.2f}**")
