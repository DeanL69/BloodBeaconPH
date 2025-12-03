import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import base64
from PIL import Image
import numpy as np
import joblib
import math

# Set style for matplotlib
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

st.set_page_config(
    page_title="BloodBeaconPH",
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
    div.stButton > button#btn_predict {
      background: linear-gradient(90deg, orangered, darkorange);
      color: white;
      padding: 0.6rem 1.4rem;
      border-radius: 10px;
      border: none;
      font-size: 16px;
      font-weight: 600;
      transition: 0.25s ease-in-out;
    }
    div.stButton > button#btn_predict:hover {
      background: linear-gradient(90deg, darkorange, orangered);
      transform: scale(1.03);
      cursor: pointer;
    }
  </style>
""", unsafe_allow_html=True)

# Title
st.title("🩸 BloodBeaconPH")
st.markdown("### Machine Learning powered system for diabetes risk prediction and analytics")

# Create tabs
tab1, tab2 = st.tabs(["📊 Statistics & Demographics", "🔍 Diabetes Prediction"])

# Load dataset
@st.cache_data
def load_data():
    try:
        df = pd.read_csv("diabetes_prediction_dataset.csv")
        return df
    except Exception as e:
        st.error(f"Error loading dataset: {e}")
        return None

# Load models
@st.cache_resource
def load_models():
    try:
        model = joblib.load("rf_diabetes_model.pkl")
        scaler = joblib.load("scaler.pkl")
        return model, scaler
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None

df = load_data()
model, scaler = load_models()

# Statistics Tab
with tab1:
    if df is not None:
        # Key Statistics Overview
        st.header("📊 Dataset Overview")
        
        col1, col2, col3, col4, col5 = st.columns(5)
        
        with col1:
            st.metric("Total Records", f"{len(df):,}", help="Total number of patient records in the dataset")
        
        with col2:
            diabetes_count = df['diabetes'].sum()
            diabetes_pct = (diabetes_count / len(df)) * 100
            st.metric("Diabetes Cases", f"{diabetes_count:,}", f"{diabetes_pct:.2f}%", 
                     delta_color="inverse", help="Number and percentage of patients with diabetes")
        
        with col3:
            avg_age = df['age'].mean()
            st.metric("Average Age", f"{avg_age:.2f} years", help="Mean age of all patients")
        
        with col4:
            avg_bmi = df['bmi'].mean()
            st.metric("Average BMI", f"{avg_bmi:.2f}", help="Mean Body Mass Index")
        
        with col5:
            avg_glucose = df['blood_glucose_level'].mean()
            st.metric("Avg Glucose", f"{avg_glucose:.2f} mg/dL", help="Mean blood glucose level")
        
        # Summary Statistics Table
        st.subheader("📋 Summary Statistics Table")
        numeric_cols = ['age', 'bmi', 'HbA1c_level', 'blood_glucose_level']
        summary_stats = df[numeric_cols].describe()
        summary_stats = summary_stats.round(2)
        summary_stats.index = ['Count', 'Mean', 'Std Dev', 'Min', '25th Percentile', 
                               'Median', '75th Percentile', 'Max']
        st.dataframe(summary_stats.style.background_gradient(cmap='YlOrRd', axis=1).format("{:.2f}"),
                    use_container_width=True, height=300)
        
        st.markdown("---")
        
        # Demographics Section
        st.header("👥 Demographics Analysis")
    
        # Gender Distribution
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Gender Distribution")
            gender_counts = df['gender'].value_counts()
            
            # Enhanced Pie Chart with Plotly
            fig = px.pie(values=gender_counts.values, names=gender_counts.index,
                        color_discrete_sequence=px.colors.qualitative.Set3,
                        hole=0.4, title="Gender Distribution")
            fig.update_traces(textposition='inside', textinfo='percent+label',
                             marker=dict(line=dict(color='#FFFFFF', width=2)),
                             texttemplate='%{label}<br>%{percent:.2%}')
            fig.update_layout(font_size=12, showlegend=True, 
                             title_font_size=16, title_x=0.5, height=400)
            st.plotly_chart(fig, use_container_width=True)
                
            # Gender Statistics Table
            gender_stats = pd.DataFrame({
                'Gender': gender_counts.index,
                'Count': gender_counts.values,
                'Percentage': (gender_counts.values / len(df) * 100).round(2)
            })
            st.dataframe(gender_stats.style.background_gradient(cmap='Blues'), 
                        use_container_width=True, hide_index=True)
        
        with col2:
            st.subheader("Age Distribution")
            
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 5), 
                                          gridspec_kw={'height_ratios': [3, 1]})
                
            # Histogram with KDE
            sns.histplot(data=df, x='age', bins=30, kde=True, ax=ax1,
                        color='#ff6b6b', edgecolor='white', linewidth=1.5, alpha=0.7)
            ax1.axvline(df['age'].mean(), color='red', linestyle='--', 
                       linewidth=2, label=f'Mean: {df["age"].mean():.2f} years')
            ax1.axvline(df['age'].median(), color='blue', linestyle='--', 
                       linewidth=2, label=f'Median: {df["age"].median():.2f} years')
            ax1.set_xlabel("Age (years)", fontsize=12, fontweight='bold')
            ax1.set_ylabel("Frequency", fontsize=12, fontweight='bold')
            ax1.set_title("Age Distribution with Density Curve", fontsize=14, fontweight='bold', pad=15)
            ax1.legend(loc='upper right', frameon=True, fancybox=True, shadow=True)
            ax1.grid(axis='y', alpha=0.3, linestyle='--')
                
            # Box plot
            sns.boxplot(data=df, x='age', ax=ax2, color='#4ecdc4', width=0.3)
            ax2.set_xlabel("Age (years)", fontsize=11, fontweight='bold')
            ax2.set_ylabel("", fontsize=11)
            ax2.set_title("Age Box Plot", fontsize=12, fontweight='bold')
            ax2.grid(axis='x', alpha=0.3, linestyle='--')
                
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()
        
        # Health Metrics
        st.header("🏥 Health Metrics Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("BMI Distribution")
            fig, ax = plt.subplots(figsize=(8, 5))
            
            # Histogram with KDE
            sns.histplot(data=df, x='bmi', bins=40, kde=True, ax=ax,
                        color='#4ecdc4', edgecolor='white', linewidth=1.5, alpha=0.7)
                
            # Add reference lines
            ax.axvline(18.5, color='green', linestyle=':', linewidth=2, label='Underweight (<18.5)')
            ax.axvline(25, color='blue', linestyle=':', linewidth=2, label='Normal (18.5-25)')
            ax.axvline(30, color='orange', linestyle=':', linewidth=2, label='Overweight (25-30)')
            ax.axvline(df['bmi'].mean(), color='red', linestyle='--', linewidth=2.5, 
                      label=f'Mean: {df["bmi"].mean():.2f}')
                
            ax.set_xlabel("BMI", fontsize=12, fontweight='bold')
            ax.set_ylabel("Frequency", fontsize=12, fontweight='bold')
            ax.set_title("BMI Distribution with Clinical Reference Lines", fontsize=14, fontweight='bold', pad=15)
            ax.legend(loc='upper right', frameon=True, fancybox=True, shadow=True, fontsize=9)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()
        
        with col2:
            st.subheader("Blood Glucose Distribution")
            fig, ax = plt.subplots(figsize=(8, 5))
            
            # Histogram with KDE
            sns.histplot(data=df, x='blood_glucose_level', bins=40, kde=True, ax=ax,
                        color='#95e1d3', edgecolor='white', linewidth=1.5, alpha=0.7)
                
            # Add clinical reference lines
            ax.axvline(100, color='green', linestyle=':', linewidth=2, label='Normal (<100)')
            ax.axvline(126, color='orange', linestyle=':', linewidth=2, label='Prediabetes (100-126)')
            ax.axvline(200, color='red', linestyle=':', linewidth=2, label='Diabetes (>126)')
            ax.axvline(df['blood_glucose_level'].mean(), color='red', linestyle='--', linewidth=2.5, 
                      label=f'Mean: {df["blood_glucose_level"].mean():.2f} mg/dL')
                
            ax.set_xlabel("Blood Glucose (mg/dL)", fontsize=12, fontweight='bold')
            ax.set_ylabel("Frequency", fontsize=12, fontweight='bold')
            ax.set_title("Blood Glucose Distribution with Clinical Thresholds", fontsize=14, fontweight='bold', pad=15)
            ax.legend(loc='upper right', frameon=True, fancybox=True, shadow=True, fontsize=9)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()
        
        # HbA1c and Risk Factors
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("HbA1c Distribution")
            fig, ax = plt.subplots(figsize=(8, 5))
            
            # Histogram with KDE
            sns.histplot(data=df, x='HbA1c_level', bins=40, kde=True, ax=ax,
                        color='#f38181', edgecolor='white', linewidth=1.5, alpha=0.7)
                
            # Add clinical reference lines
            ax.axvline(5.7, color='green', linestyle=':', linewidth=2, label='Normal (<5.7%)')
            ax.axvline(6.5, color='orange', linestyle=':', linewidth=2, label='Prediabetes (5.7-6.5%)')
            ax.axvline(df['HbA1c_level'].mean(), color='red', linestyle='--', linewidth=2.5, 
                      label=f'Mean: {df["HbA1c_level"].mean():.2f}%')
            ax.axvline(6.5, color='red', linestyle=':', linewidth=2, label='Diabetes (>6.5%)')
                
            ax.set_xlabel("HbA1c Level (%)", fontsize=12, fontweight='bold')
            ax.set_ylabel("Frequency", fontsize=12, fontweight='bold')
            ax.set_title("HbA1c Distribution with Clinical Thresholds", fontsize=14, fontweight='bold', pad=15)
            ax.legend(loc='upper right', frameon=True, fancybox=True, shadow=True, fontsize=9)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()
        
        with col2:
            st.subheader("Risk Factors Prevalence")
            risk_factors = {
                'Hypertension': df['hypertension'].sum(),
                'Heart Disease': df['heart_disease'].sum(),
                'Diabetes': df['diabetes'].sum()
            }
            risk_pct = {k: (v / len(df) * 100) for k, v in risk_factors.items()}
            
            # Enhanced bar chart
            fig, ax = plt.subplots(figsize=(8, 5))
            colors = ['#ff6b6b', '#4ecdc4', '#f38181']
            bars = ax.bar(risk_factors.keys(), risk_factors.values(), 
                         color=colors, edgecolor='white', linewidth=2, alpha=0.8)
                
            # Add percentage labels
            for i, (key, val) in enumerate(risk_factors.items()):
                height = val
                pct = risk_pct[key]
                ax.text(i, height, f'{val:,}\n({pct:.2f}%)', 
                       ha='center', va='bottom', fontweight='bold', fontsize=11)
                
            ax.set_ylabel("Number of Cases", fontsize=12, fontweight='bold')
            ax.set_title("Risk Factors Prevalence", fontsize=14, fontweight='bold', pad=15)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            plt.xticks(rotation=15, ha='right')
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()
            
        # Risk Factors Table
        risk_df = pd.DataFrame({
            'Risk Factor': list(risk_factors.keys()),
            'Cases': list(risk_factors.values()),
            'Percentage': [f"{p:.2f}%" for p in risk_pct.values()]
        })
        st.dataframe(risk_df.style.background_gradient(cmap='Reds'), 
                    use_container_width=True, hide_index=True)
        
        # Diabetes by Demographics
        st.header("📈 Diabetes Analysis by Demographics")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Diabetes by Gender")
            diabetes_by_gender = df.groupby('gender')['diabetes'].agg(['sum', 'count'])
            diabetes_by_gender['percentage'] = (diabetes_by_gender['sum'] / diabetes_by_gender['count']) * 100
                
            # Enhanced bar chart with grouped data
            fig, ax = plt.subplots(figsize=(8, 5))
            x = np.arange(len(diabetes_by_gender.index))
            width = 0.35
                
            bars1 = ax.bar(x - width/2, diabetes_by_gender['sum'], width, 
                          label='With Diabetes', color='#ff6b6b', edgecolor='white', linewidth=2, alpha=0.8)
            bars2 = ax.bar(x + width/2, diabetes_by_gender['count'] - diabetes_by_gender['sum'], width,
                          label='Without Diabetes', color='#4ecdc4', edgecolor='white', linewidth=2, alpha=0.8)
                
            # Add percentage labels
            for i, (idx, row) in enumerate(diabetes_by_gender.iterrows()):
                ax.text(i, row['percentage'] * diabetes_by_gender['count'].iloc[i] / 100 + 500, 
                       f"{row['percentage']:.2f}%", ha='center', va='bottom', 
                       fontweight='bold', fontsize=12, color='darkred')
                
            ax.set_ylabel("Number of Cases", fontsize=12, fontweight='bold')
            ax.set_xlabel("Gender", fontsize=12, fontweight='bold')
            ax.set_title("Diabetes Prevalence by Gender", fontsize=14, fontweight='bold', pad=15)
            ax.set_xticks(x)
            ax.set_xticklabels(diabetes_by_gender.index)
            ax.legend(loc='upper right', frameon=True, fancybox=True, shadow=True)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()
                
            # Gender Diabetes Table
            gender_diabetes_df = pd.DataFrame({
                'Gender': diabetes_by_gender.index,
                'With Diabetes': diabetes_by_gender['sum'].values,
                'Without Diabetes': (diabetes_by_gender['count'] - diabetes_by_gender['sum']).values,
                'Diabetes Rate (%)': diabetes_by_gender['percentage'].values.round(2)
            })
            st.dataframe(gender_diabetes_df.style.background_gradient(cmap='Reds', subset=['Diabetes Rate (%)']), 
                        use_container_width=True, hide_index=True)
        
        with col2:
            st.subheader("Diabetes by Age Group")
            df['age_group'] = pd.cut(df['age'], bins=[0, 30, 45, 60, 100], 
                                 labels=['<30', '30-45', '45-60', '60+'])
            diabetes_by_age = df.groupby('age_group')['diabetes'].agg(['sum', 'count'])
            diabetes_by_age['percentage'] = (diabetes_by_age['sum'] / diabetes_by_age['count']) * 100
                
            # Enhanced bar chart
            fig, ax = plt.subplots(figsize=(8, 5))
            colors_gradient = ['#ffcccc', '#ff9999', '#ff6666', '#ff3333']
            bars = ax.bar(diabetes_by_age.index.astype(str), diabetes_by_age['percentage'], 
                         color=colors_gradient, edgecolor='white', linewidth=2, alpha=0.8)
                
            # Add value labels and count
            for i, (idx, row) in enumerate(diabetes_by_age.iterrows()):
                ax.text(i, row['percentage'], 
                       f"{row['percentage']:.2f}%\n({int(row['sum'])}/{int(row['count'])})", 
                       ha='center', va='bottom', fontweight='bold', fontsize=11)
                
            ax.set_ylabel("Diabetes Rate (%)", fontsize=12, fontweight='bold')
            ax.set_xlabel("Age Group", fontsize=12, fontweight='bold')
            ax.set_title("Diabetes Prevalence by Age Group", fontsize=14, fontweight='bold', pad=15)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()
                
            # Age Group Diabetes Table
            age_diabetes_df = pd.DataFrame({
                'Age Group': diabetes_by_age.index.astype(str),
                'With Diabetes': diabetes_by_age['sum'].values.astype(int),
                'Total Cases': diabetes_by_age['count'].values.astype(int),
                'Diabetes Rate (%)': diabetes_by_age['percentage'].values.round(2)
            })
            st.dataframe(age_diabetes_df.style.background_gradient(cmap='Reds', subset=['Diabetes Rate (%)']), 
                        use_container_width=True, hide_index=True)
        
        # Comparison: Diabetes vs Non-Diabetes
        st.header("⚖️ Diabetes vs Non-Diabetes Comparison")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("BMI Comparison")
            fig, ax = plt.subplots(figsize=(8, 5))
            
            diabetes_bmi = df[df['diabetes'] == 1]['bmi']
            no_diabetes_bmi = df[df['diabetes'] == 0]['bmi']
            
            ax.hist(no_diabetes_bmi, bins=30, alpha=0.6, label='No Diabetes', 
                color='#4ecdc4', edgecolor='white', linewidth=1.5)
            ax.hist(diabetes_bmi, bins=30, alpha=0.6, label='Diabetes', 
                    color='#ff6b6b', edgecolor='white', linewidth=1.5)
            
            ax.axvline(no_diabetes_bmi.mean(), color='#4ecdc4', linestyle='--', 
                       linewidth=2, label=f'No Diabetes Mean: {no_diabetes_bmi.mean():.2f}')
            ax.axvline(diabetes_bmi.mean(), color='#ff6b6b', linestyle='--', 
                       linewidth=2, label=f'Diabetes Mean: {diabetes_bmi.mean():.2f}')
            
            ax.set_xlabel("BMI", fontsize=12, fontweight='bold')
            ax.set_ylabel("Frequency", fontsize=12, fontweight='bold')
            ax.set_title("BMI Distribution: Diabetes vs Non-Diabetes", fontsize=14, fontweight='bold', pad=15)
            ax.legend(loc='upper right', frameon=True, fancybox=True, shadow=True)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()
        
        with col2:
            st.subheader("Blood Glucose Comparison")
            fig, ax = plt.subplots(figsize=(8, 5))
            
            diabetes_glucose = df[df['diabetes'] == 1]['blood_glucose_level']
            no_diabetes_glucose = df[df['diabetes'] == 0]['blood_glucose_level']
            
            ax.hist(no_diabetes_glucose, bins=30, alpha=0.6, label='No Diabetes', 
                    color='#95e1d3', edgecolor='white', linewidth=1.5)
            ax.hist(diabetes_glucose, bins=30, alpha=0.6, label='Diabetes', 
                    color='#f38181', edgecolor='white', linewidth=1.5)
            
            ax.axvline(no_diabetes_glucose.mean(), color='#95e1d3', linestyle='--', 
                       linewidth=2, label=f'No Diabetes Mean: {no_diabetes_glucose.mean():.2f}')
            ax.axvline(diabetes_glucose.mean(), color='#f38181', linestyle='--', 
                       linewidth=2, label=f'Diabetes Mean: {diabetes_glucose.mean():.2f}')
            
            ax.set_xlabel("Blood Glucose (mg/dL)", fontsize=12, fontweight='bold')
            ax.set_ylabel("Frequency", fontsize=12, fontweight='bold')
            ax.set_title("Blood Glucose Distribution: Diabetes vs Non-Diabetes", fontsize=14, fontweight='bold', pad=15)
            ax.legend(loc='upper right', frameon=True, fancybox=True, shadow=True)
            ax.grid(axis='y', alpha=0.3, linestyle='--')
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()
        
        # Comparison Statistics Table
        st.subheader("📊 Comparison Statistics")
        comparison_stats = pd.DataFrame({
        'Metric': ['BMI', 'Blood Glucose (mg/dL)', 'HbA1c (%)', 'Age'],
        'No Diabetes (Mean)': [
            df[df['diabetes'] == 0]['bmi'].mean(),
            df[df['diabetes'] == 0]['blood_glucose_level'].mean(),
            df[df['diabetes'] == 0]['HbA1c_level'].mean(),
            df[df['diabetes'] == 0]['age'].mean()
        ],
        'Diabetes (Mean)': [
            df[df['diabetes'] == 1]['bmi'].mean(),
            df[df['diabetes'] == 1]['blood_glucose_level'].mean(),
            df[df['diabetes'] == 1]['HbA1c_level'].mean(),
            df[df['diabetes'] == 1]['age'].mean()
        ],
        'Difference': [
            df[df['diabetes'] == 1]['bmi'].mean() - df[df['diabetes'] == 0]['bmi'].mean(),
            df[df['diabetes'] == 1]['blood_glucose_level'].mean() - df[df['diabetes'] == 0]['blood_glucose_level'].mean(),
            df[df['diabetes'] == 1]['HbA1c_level'].mean() - df[df['diabetes'] == 0]['HbA1c_level'].mean(),
            df[df['diabetes'] == 1]['age'].mean() - df[df['diabetes'] == 0]['age'].mean()
        ]
        })
        comparison_stats = comparison_stats.round(2)
        st.dataframe(comparison_stats.style.background_gradient(cmap='RdYlGn_r', subset=['Difference']).format({
        'No Diabetes (Mean)': '{:.2f}',
        'Diabetes (Mean)': '{:.2f}',
        'Difference': '{:.2f}'
        }),
                use_container_width=True, hide_index=True)
        
        st.markdown("---")
        st.caption("📊 Statistics Dashboard by BloodBeaconPH Analytics")
    
    else:
        st.error("Unable to load dataset. Please ensure 'diabetes_prediction_dataset.csv' is in the project directory.")

# Prediction Tab
with tab2:
    # Background image styling for prediction tab
    def load_bg(path):
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    
    try:
        BG_PATH = r"main/Welcome to BloodBeaconPH.png"
        bg_base64 = load_bg(BG_PATH)
        
        st.markdown(
            f"""
            <style>
              .stApp {{
                background: url("data:image/png;base64,{bg_base64}");
                background-size: cover;
                background-position: center;
                background-repeat: no-repeat;
                background-attachment: fixed;
              }}
              .block-container {{
                background-color: rgba(0,0,0,0.12);
                border-radius: 2rem;
                padding: 2rem;
                backdrop-filter: blur(6px);
              }}
              input[type="number"] {{
                all: unset !important;
                display: block;
                width: 100%;
                background-color: white;
                color: black;
                padding: 0.4rem;
                border-radius: 0.6rem;
                border: 1px solid #ccc;
                font-size: 1rem;
              }}
            </style>
            """,
            unsafe_allow_html=True,
        )
    except:
        pass
    
    st.markdown("""
    <script>
    document.addEventListener("input",(e)=>{
      const t=e.target;
      if(t.tagName==="INPUT" && t.type==="text"){
          // AGE strictly integer-only
          if(t.placeholder.includes("Age")){
              t.value = t.value.replace(/[^0-9]/g,"");
              return;
          }
          // Others: allow digits + single decimal
          t.value = t.value
            .replace(/[^0-9.]/g,"")
            .replace(/\\.(?=.*\\.)/g,"");
      }
    });
    </script>
    """, unsafe_allow_html=True)
    
    if model is None or scaler is None:
        st.error("⚠️ Models not loaded. Please ensure 'rf_diabetes_model.pkl' and 'scaler.pkl' are in the project directory.")
    else:
        with st.sidebar:
            st.subheader("👨‍⚕️ Physician Console")
            st.write("Dr. Gary Glucose A.I")
            st.caption("Endocrinologist • PH Biomarker Specialist")
            st.write("""
            Specialized in glucose pattern recognition and chronic illness risk assessment.  
            Passionate about diagnostics and preventive healthcare.
            """)
        
        st.header("🩸 BloodBeaconPH - Diabetes Prediction")
        st.write("Dr. Gary Glucose at your service. I am a Machine Learning powered system for predicting your risk of diabetes configured for PH Clinical trends.")
        
        with st.expander("🧾 PH Medical Glossary"):
            st.write("""
            HbA1c — measures average blood sugar in the last 2–3 months.  
            Glucose mg/dL — current blood sugar concentration.  
            BMI — body mass index based on height and weight.  
            Hypertension — high blood pressure, a diabetes risk factor.
            """)
        
        st.subheader("🧍 Patient Profile")
        
        gender = st.selectbox("Gender", ["Male","Female"], key=("gender_select_main"))
        age = st.text_input("Age (years)", value=("30"))
        
        try:
            age = int(float(age))
        except:
            age = 30
        
        st.subheader("📏 BMI Calculator")
        
        if ("bmi_calc_value" not in st.session_state):
            st.session_state.bmi_calc_value = None
        
        weight = st.text_input("Weight (kg)", value=("70.00"))
        height = st.text_input("Height (cm)", value=("170.00"))
        
        try:
            weight = round(float(weight), 2)
        except:
            weight = 70.00
        
        try:
            height = round(float(height), 2)
        except:
            height = 170.00
        
        if (st.button("Compute BMI", key=("btn_bmi"))):
            bmi_temp = weight / ((height / 100) ** 2)
            st.session_state.bmi_calc_value = round(bmi_temp, 2)
            st.metric("✅ Calculated BMI", f"{bmi_temp:.2f}")
        
        bmi = st.session_state.bmi_calc_value
        
        st.subheader("🧬 Patient Biomarkers")
        
        hba1c = st.text_input("HbA1c (%)", value=("5.50"))
        glucose = st.text_input("Blood Glucose (mg/dL)", value=("100.00"))
        
        hypertension = st.selectbox("Hypertension [0=none, 1=yes]", [0, 1], key=("input_htn_main"))
        heart_disease = st.selectbox("Heart Disease [0=none, 1=yes]", [0, 1], key=("input_hd_main"))
        
        try:
            hba1c = round(float(hba1c), 2)
        except:
            hba1c = 5.50
        
        try:
            glucose = round(float(glucose), 2)
        except:
            glucose = 100.00
        
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Age", f"{age}")
        c2.metric("BMI", ("--" if (bmi is None) else f"{bmi:.2f}"))
        c3.metric("Glucose", f"{glucose:.2f}")
        c4.metric("HbA1c", f"{hba1c:.2f}")
        
        scan_ready = False
        if (bmi is None):
            st.warning("🔐 Scan lock: BMI must be computed first.")
        else:
            scan_ready = True
        
        gender_encoded = 1 if (gender == "Male") else 0
        X = np.array([[gender_encoded, age, hypertension, heart_disease, bmi, hba1c, glucose]])
        console = st.empty()
        
        if (st.button("🔍 Initiate Beacon Scan", key=("btn_predict"), disabled=(not scan_ready))):
            st.subheader("📊 Biomarker Breakdown FINDRISC (Finnish Diabetes Risk Score)")
            
            if age < 35: age_pts = 0
            elif age < 45: age_pts = 2
            elif age < 55: age_pts = 4
            else: age_pts = 6
            
            if bmi is None:
                bmi_pts = 0
            elif bmi < 23: bmi_pts = 0
            elif bmi < 25: bmi_pts = 1
            elif bmi < 30: bmi_pts = 2
            else: bmi_pts = 4
            
            htn_pts = 3 if hypertension == 1 else 0
            heart_pts = 3 if heart_disease == 1 else 0
            
            if glucose < 100: glu_pts = 0
            elif glucose < 126: glu_pts = 3
            else: glu_pts = 6
            
            if hba1c < 5.7: a1c_pts = 0
            elif hba1c < 6.5: a1c_pts = 3
            else: a1c_pts = 6
            
            values = [
                (age_pts / 6) * 100,
                (bmi_pts / 4) * 100,
                (glu_pts / 6) * 100,
                (a1c_pts / 6) * 100,
                (htn_pts / 3) * 100,
                (heart_pts / 3) * 100
            ]
            
            labels = [
                "Age",
                "BMI",
                "Glucose",
                "HbA1c",
                "Hypertension",
                "Heart Disease"
            ]
            
            def bar_color(v):
                if (v >= 90): return "red"
                if (v >= 80): return "orangered"
                if (v >= 70): return "darkorange"
                if (v >= 60): return "orange"
                return "gray"
            
            colors = list(map(bar_color, values))
            
            fig, ax = plt.subplots(figsize=(10, 5))
            ax.bar(labels, values)
            
            for i, bar in enumerate(ax.patches):
                bar.set_facecolor(colors[i])
            
            ax.set_title("PH Clinical Biomarker Levels - FINDRISC (Finnish Diabetes Risk Score)", fontsize=(14))
            ax.set_ylabel("Risk Contribution (%)", fontsize=(12))
            ax.set_ylim(0, 110)
            ax.grid(axis=("y"), alpha=0.2)
            
            for i, v in enumerate(values):
                ax.text(i, v + 2, f"{v:.2f}%", ha=("center"), fontsize=(12), weight=("bold"))
            
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()
            
            total_findrisc = age_pts + bmi_pts + glu_pts + a1c_pts + htn_pts + heart_pts
            r_live = total_findrisc / 28
            
            st.subheader("📡 Live Risk Radar (PH Clinical Index)")
            st.progress(r_live)
            st.caption(f"Current system threat index: {r_live * 100:.2f}%")
            
            console.write("Calibrating hematology sensors...")
            console.write("Reading glucose and HbA1c matrix...")
            console.write("Firing predictive core...")
            
            X_scaled = scaler.transform(X)
            result = model.predict(X_scaled)[0]
            
            if (result == 1):
                st.error("🚨 High diabetes risk detected.")
                console.write("A probability of insulin resistance alert.")
            else:
                st.success("✅ No high diabetes risk detected.")
                st.balloons()
                console.write("All vitals optimal, sir.")
        
        st.write("---")
        st.caption("Diagnostics by Dr. Gary Glucose from BloodBeaconPH system core.")
