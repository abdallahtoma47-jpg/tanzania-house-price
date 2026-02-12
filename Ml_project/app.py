import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Page config
st.set_page_config(
    page_title="Tanzania House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# Load models and encoders
@st.cache_resource
def load_artifacts():
    model = joblib.load('model.pkl')
    le_city = joblib.load('le_city.pkl')
    le_location = joblib.load('le_location.pkl')
    le_property = joblib.load('le_property.pkl')
    try:
        scaler = joblib.load('scaler.pkl')
    except:
        scaler = None
    return model, le_city, le_location, le_property, scaler

def main():
    # Title and description
    st.title("🏠 Tanzania House Price Prediction System")
    st.markdown("""
    <div style='background-color: #f0f2f6; padding: 20px; border-radius: 10px; margin-bottom: 20px;'>
    <h3 style='color: #0066cc;'>🇹🇿 Karibu! Welcome to the Tanzania Real Estate Price Predictor</h3>
    <p>This AI-powered application predicts house prices in Tanzanian cities based on various features.
    The model was trained on real estate data from Dar es Salaam, Arusha, Mwanza, and other major cities.</p>
    </div>
    """, unsafe_allow_html=True)

    # Load artifacts
    try:
        model, le_city, le_location, le_property, scaler = load_artifacts()
        model_loaded = True
    except:
        st.error("⚠️ Model files not found! Please ensure model.pkl and encoder files are in the same directory.")
        model_loaded = False

    if model_loaded:
        # Create two columns
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📍 Location Details")
            
            city = st.selectbox(
                "Select City",
                options=le_city.classes_,
                help="Choose the city where the property is located"
            )
            
            location = st.selectbox(
                "Select Location/Area",
                options=le_location.classes_,
                help="Specific neighborhood or area"
            )
            
            property_type = st.selectbox(
                "Property Type",
                options=le_property.classes_,
                help="Type of residential property"
            )

            distance_cbd = st.slider(
                "Distance from CBD (km)",
                min_value=0.0,
                max_value=30.0,
                value=5.0,
                step=0.5,
                help="Distance from Central Business District in kilometers"
            )

        with col2:
            st.subheader("🏠 Property Details")
            
            bedrooms = st.number_input(
                "Number of Bedrooms",
                min_value=1,
                max_value=10,
                value=3,
                step=1
            )
            
            bathrooms = st.number_input(
                "Number of Bathrooms",
                min_value=1,
                max_value=7,
                value=2,
                step=1
            )
            
            square_feet = st.number_input(
                "Square Feet (Area)",
                min_value=200,
                max_value=5000,
                value=1200,
                step=50,
                help="Total floor area in square feet"
            )
            
            age_years = st.number_input(
                "Age of Property (Years)",
                min_value=0,
                max_value=50,
                value=5,
                step=1
            )
            
            parking_spaces = st.number_input(
                "Parking Spaces",
                min_value=0,
                max_value=5,
                value=1,
                step=1
            )

        # Amenities section
        st.subheader("✨ Amenities")
        col3, col4, col5 = st.columns(3)
        
        with col3:
            has_furniture = st.checkbox("Furnished", value=False)
        
        with col4:
            has_ac = st.checkbox("Air Conditioning", value=False)

        # Predict button
        if st.button("🔮 PREDICT HOUSE PRICE", type="primary", use_container_width=True):
            
            # Prepare features
            city_encoded = le_city.transform([city])[0]
            location_encoded = le_location.transform([location])[0]
            property_encoded = le_property.transform([property_type])[0]
            
            features = np.array([[
                bedrooms, bathrooms, square_feet, age_years,
                distance_cbd, parking_spaces, 
                1 if has_furniture else 0,
                1 if has_ac else 0,
                city_encoded, location_encoded, property_encoded
            ]])
            
            # Scale features if Linear Regression
            if scaler:
                features = scaler.transform(features)
            
            # Make prediction
            prediction = model.predict(features)[0]
            
            # Display prediction
            st.markdown("---")
            st.markdown("### 📊 PREDICTION RESULT")
            
            # Create nice display
            col_result1, col_result2, col_result3 = st.columns(3)
            
            with col_result1:
                st.metric(
                    label="Estimated Price",
                    value=f"TZS {prediction:,.0f}",
                    delta=f"{(prediction/1000000):.1f} Million TZS"
                )
            
            with col_result2:
                # Price per square foot
                price_per_sqft = prediction / square_feet
                st.metric(
                    label="Price per Sq.Ft",
                    value=f"TZS {price_per_sqft:,.0f}"
                )
            
            with col_result3:
                # Price category
                if prediction < 100000000:
                    category = "💰 Affordable"
                elif prediction < 250000000:
                    category = "🏡 Mid-Range"
                elif prediction < 500000000:
                    category = "✨ Premium"
                else:
                    category = "👑 Luxury"
                st.metric(
                    label="Property Category",
                    value=category
                )
            
            # Additional information
            st.info(f"📍 **Location:** {property_type} in {location}, {city}")
            st.success("✅ Prediction generated successfully! Note: This is an AI-powered estimate based on market trends.")

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: gray; padding: 10px;'>
        <p>🇹🇿 Tanzania AI Real Estate Project | Machine Learning Model Deployment</p>
        <p style='font-size: 12px;'>© 2026 | Group Project - All Rights Reserved</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
