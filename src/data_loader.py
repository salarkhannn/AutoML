import pandas as pd
import streamlit as st

def load_csv(uploaded_file):
    """
    Loads a CSV file into a pandas DataFrame.
    """
    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            return df
        except Exception as e:
            st.error(f"Error loading file: {e}")
            return None
    return None
