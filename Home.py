import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import base64
from PIL import Image

st.set_page_config(
    page_title="BloodBeaconPH - Statistics",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stat-box {
        background-color: rgba(255, 255, 255, 0.1);
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
        backdrop-filter: blur(10px);
    }
    h1 {
        color: #ff4500;
    }
    .stButton>button {
        background: linear-gradient(90deg, orangered, darkorange);
        color: white;
        padding: 0.6rem 1.4rem;
        border-radius: 10px;
        border: none;
        font-size: 16px;
        font-weight: 600;
        transition: 0.25s ease-in-out;
    }
    .stButton>button:hover {
        background: linear-gradient(90deg, darkorange, orangered);
        transform: scale(1.03);
    }
    </style>
    """, unsafe_allow_html=True)

# Navigation button at top left
col1, col2 = st.columns([1, 10])
with col1:
    if st.button("🔍 Predict", key="nav_predict"):
        st.switch_page("pages/Prediction.py")

st.title("🩸 BloodBeaconPH - Statistics & Demographics")
st.markdown("### Comprehensive Diabetes Dataset Analytics")

# Load dataset
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("diabetes_prediction_dataset.csv")
        return df
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return None

df = load_data()

if df is not None:
    # Key Statistics Overview
    st.header("📊 Dataset Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Records", f"{len(df):,}")
    
    with col2:
        diabetes_count = df['diabetes'].sum()
        diabetes_pct = (diabetes_count / len(df)) * 100
        st.metric("Diabetes Cases", f"{diabetes_count:,}", f"{diabetes_pct:.1f}%")
    
    with col3:
        avg_age = df['age'].mean()
        st.metric("Average Age", f"{avg_age:.1f} years")
    
    with col4:
        avg_bmi = df['bmi'].mean()
        st.metric("Average BMI", f"{avg_bmi:.2f}")
    
    st.markdown("---")
    
    # Demographics Section
    st.header("👥 Demographics Analysis")
    
    # Gender Distribution
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Gender Distribution")
        gender_counts = df['gender'].value_counts()
        fig, ax = plt.subplots(figsize=(8, 6))
        colors = ['#ff6b6b', '#4ecdc4', '#95e1d3']
        ax.pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%', 
               colors=colors[:len(gender_counts)], startangle=90)
        ax.set_title("Gender Distribution", fontsize=14, fontweight='bold')
        st.pyplot(fig)
        plt.close()
    
    with col2:
        st.subheader("Age Distribution")
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.hist(df['age'], bins=30, color='#ff6b6b', edgecolor='black', alpha=0.7)
        ax.set_xlabel("Age (years)", fontsize=12)
        ax.set_ylabel("Frequency", fontsize=12)
        ax.set_title("Age Distribution", fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        st.pyplot(fig)
        plt.close()
    
    # Health Metrics
    st.header("🏥 Health Metrics Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("BMI Distribution")
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.hist(df['bmi'], bins=40, color='#4ecdc4', edgecolor='black', alpha=0.7)
        ax.axvline(df['bmi'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["bmi"].mean():.2f}')
        ax.set_xlabel("BMI", fontsize=12)
        ax.set_ylabel("Frequency", fontsize=12)
        ax.set_title("BMI Distribution", fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        st.pyplot(fig)
        plt.close()
    
    with col2:
        st.subheader("Blood Glucose Distribution")
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.hist(df['blood_glucose_level'], bins=40, color='#95e1d3', edgecolor='black', alpha=0.7)
        ax.axvline(df['blood_glucose_level'].mean(), color='red', linestyle='--', linewidth=2, 
                   label=f'Mean: {df["blood_glucose_level"].mean():.2f} mg/dL')
        ax.set_xlabel("Blood Glucose (mg/dL)", fontsize=12)
        ax.set_ylabel("Frequency", fontsize=12)
        ax.set_title("Blood Glucose Distribution", fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        st.pyplot(fig)
        plt.close()
    
    # HbA1c and Risk Factors
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("HbA1c Distribution")
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.hist(df['HbA1c_level'], bins=40, color='#f38181', edgecolor='black', alpha=0.7)
        ax.axvline(df['HbA1c_level'].mean(), color='red', linestyle='--', linewidth=2, 
                   label=f'Mean: {df["HbA1c_level"].mean():.2f}%')
        ax.set_xlabel("HbA1c Level (%)", fontsize=12)
        ax.set_ylabel("Frequency", fontsize=12)
        ax.set_title("HbA1c Distribution", fontsize=14, fontweight='bold')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        st.pyplot(fig)
        plt.close()
    
    with col2:
        st.subheader("Risk Factors")
        fig, ax = plt.subplots(figsize=(8, 6))
        risk_factors = {
            'Hypertension': df['hypertension'].sum(),
            'Heart Disease': df['heart_disease'].sum(),
            'Diabetes': df['diabetes'].sum()
        }
        bars = ax.bar(risk_factors.keys(), risk_factors.values(), 
                     color=['#ff6b6b', '#4ecdc4', '#f38181'])
        ax.set_ylabel("Number of Cases", fontsize=12)
        ax.set_title("Risk Factors Prevalence", fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        for i, (key, val) in enumerate(risk_factors.items()):
            ax.text(i, val, f'{val:,}', ha='center', va='bottom', fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        st.pyplot(fig)
        plt.close()
    
    # Diabetes by Demographics
    st.header("📈 Diabetes Analysis by Demographics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Diabetes by Gender")
        diabetes_by_gender = df.groupby('gender')['diabetes'].agg(['sum', 'count'])
        diabetes_by_gender['percentage'] = (diabetes_by_gender['sum'] / diabetes_by_gender['count']) * 100
        
        fig, ax = plt.subplots(figsize=(8, 6))
        bars = ax.bar(diabetes_by_gender.index, diabetes_by_gender['percentage'], 
                     color=['#ff6b6b', '#4ecdc4'])
        ax.set_ylabel("Diabetes Rate (%)", fontsize=12)
        ax.set_title("Diabetes Prevalence by Gender", fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        for i, (idx, row) in enumerate(diabetes_by_gender.iterrows()):
            ax.text(i, row['percentage'], f"{row['percentage']:.1f}%", 
                   ha='center', va='bottom', fontweight='bold')
        st.pyplot(fig)
        plt.close()
    
    with col2:
        st.subheader("Diabetes by Age Group")
        df['age_group'] = pd.cut(df['age'], bins=[0, 30, 45, 60, 100], 
                                 labels=['<30', '30-45', '45-60', '60+'])
        diabetes_by_age = df.groupby('age_group')['diabetes'].agg(['sum', 'count'])
        diabetes_by_age['percentage'] = (diabetes_by_age['sum'] / diabetes_by_age['count']) * 100
        
        fig, ax = plt.subplots(figsize=(8, 6))
        bars = ax.bar(diabetes_by_age.index.astype(str), diabetes_by_age['percentage'], 
                     color='#f38181')
        ax.set_ylabel("Diabetes Rate (%)", fontsize=12)
        ax.set_xlabel("Age Group", fontsize=12)
        ax.set_title("Diabetes Prevalence by Age Group", fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        for i, (idx, row) in enumerate(diabetes_by_age.iterrows()):
            ax.text(i, row['percentage'], f"{row['percentage']:.1f}%", 
                   ha='center', va='bottom', fontweight='bold')
        st.pyplot(fig)
        plt.close()
    
    # Correlation Analysis
    st.header("🔗 Correlation Analysis")
    
    numeric_cols = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level', 'diabetes']
    corr_matrix = df[numeric_cols].corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                square=True, linewidths=1, cbar_kws={"shrink": 0.8}, ax=ax)
    ax.set_title("Correlation Matrix of Key Variables", fontsize=14, fontweight='bold', pad=20)
    st.pyplot(fig)
    plt.close()
    
    st.markdown("---")
    st.caption("📊 Statistics Dashboard by BloodBeaconPH Analytics")

else:
    st.error("Unable to load dataset. Please ensure 'diabetes_prediction_dataset.csv' is in the project directory.")

