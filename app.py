import streamlit as st
import pandas as pd  
import joblib
import os
import numpy as np

# Get the directory where this script is located
script_dir = os.path.dirname(os.path.abspath(__file__))

# Load model and data with error handling
try:
    model = joblib.load(os.path.join(script_dir, 'stacking_model.pkl')) 
    scaler = joblib.load(os.path.join(script_dir, 'scaler.pkl')) 
    columns = joblib.load(os.path.join(script_dir, 'columns.pkl'))  
    df = pd.read_csv(os.path.join(script_dir, 'CAR_DETAILS.csv'))
except FileNotFoundError as e:
    st.error(f"❌ Error: File not found - {e}")
    st.stop()

st.title('🚗 Car Price Prediction')  
st.header('Car Price Prediction System') 

# Create two columns for better layout
col1, col2 = st.columns(2)

with col1:
    car_names = sorted(df['name'].dropna().unique().tolist())
    car_name = st.selectbox('Select Car Name', car_names) 
    st.info(f'✓ Selected: {car_name}')
    
    year = st.selectbox('Select Car Buying Year', [2007, 2012, 2017, 2014, 2016, 2015, 2019, 2013, 2018, 2011, 2010,
           2009, 2006, 1996, 2005, 2008, 2004, 1998, 2003, 2002, 2020, 2000,
           1999, 2001, 1995, 1997, 1992]) 
    st.info(f'✓ Year: {year}')
    
    km_driven = st.slider('Select Car KM Driven', 0, 500000, 5000) 
    st.info(f'✓ KM Driven: {km_driven:,}')
    
    fuel = st.radio('Select Fuel Type', ['Petrol', 'Diesel', 'CNG', 'LPG', 'Electric']) 
    st.info(f'✓ Fuel: {fuel}')

with col2:
    seller_type = st.selectbox('Select Seller Type', ['Individual', 'Dealer', 'Trustmark Dealer']) 
    st.info(f'✓ Seller: {seller_type}')
    
    transmission = st.selectbox('Select Transmission', ['Manual', 'Automatic'])  
    st.info(f'✓ Transmission: {transmission}')
    
    owner_type = st.radio('Select Owner Type', ['First Owner', 'Second Owner', 'Fourth & Above Owner', 'Third Owner', 'Test Drive Car']) 
    st.info(f'✓ Owner: {owner_type}')
    
    car_age = st.slider('Select Current Car Age (Years)', 0, 50, 12) 
    st.info(f'✓ Age: {car_age} years')

km_per_year = st.number_input('Enter KM Per Year', min_value=0.0, step=100.0) 
st.info(f'✓ KM/Year: {km_per_year:,.0f}')

st.divider()

if st.button('🔮 Predict Car Price', use_container_width=True):
    try:
        raw_input = {
            f'name_{car_name}': 1,
            f'year_{year}': 1,
            'km_driven': km_driven,
            f'fuel_{fuel}': 1,
            f'seller_type_{seller_type}': 1,
            f'transmission_{transmission}': 1,
            f'owner_{owner_type}': 1,
            'car_age': car_age,
            'km_per_year': km_per_year
        }

        input_df = pd.DataFrame([raw_input])

        # Add missing columns with 0
        for col in columns:
            if col not in input_df.columns:
                input_df[col] = 0

        # Reorder columns to match training data
        input_df = input_df[columns]

        # Scale the input
        scaled_input = scaler.transform(input_df)

        # Make prediction
        prediction = model.predict(scaled_input)[0]
        
        # Clamp negative predictions to minimum car price (₹50,000)
        min_price = 50000
        prediction = max(prediction, min_price)
        
        # Display result with styling
        st.success('✅ Prediction Complete!')
        st.balloons()
        
        col_pred1, col_pred2 = st.columns(2)
        with col_pred1:
            st.metric("Estimated Price", f"₹ {prediction:,.2f}", delta="Approx.")
        with col_pred2:
            st.metric("Price Range", f"₹ {prediction*0.9:,.0f} - ₹ {prediction*1.1:,.0f}")
            
    except Exception as e:
        st.error(f"❌ Prediction Error: {str(e)}")
        st.stop()