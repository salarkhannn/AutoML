import streamlit as st

def load_custom_css():
    """
    Injects custom CSS to enhance the application's UI.
    Focuses on better metrics, spacing, and cleaner headers.
    """
    st.markdown("""
        <style>
        /* Main Container Padding */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2rem;
        }
        
        /* Custom Card for Metrics */
        div[data-testid="stMetric"] {
            background-color: #1E293B;
            border: 1px solid #334155;
            padding: 1rem;
            border-radius: 0.5rem;
            color: #E2E8F0;
        }
        
        /* Headers */
        h1, h2, h3 {
            color: #F8FAFC !important;
            font-family: 'Helvetica Neue', sans-serif;
            font-weight: 600;
        }
        
        /* Remove Deploy Button and Menu for cleaner look (optional) */
        #MainMenu {visibility: hidden;}
        header {visibility: hidden;}
        footer {visibility: hidden;}
        
        /* Sidebar Styling */
        section[data-testid="stSidebar"] {
            background-color: #0F172A;
            border-right: 1px solid #334155;
        }
        
        /* Button Styling Update */
        div.stButton > button {
            border-radius: 6px;
            font-weight: 500;
        }
        </style>
    """, unsafe_allow_html=True)
