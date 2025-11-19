import streamlit as st

def main():
    st.set_page_config(page_title="AutoML Classification", page_icon="🤖", layout="wide")
    
    st.title("🤖 AutoML System for Classification")
    st.write("Welcome to the AutoML Classification System. Upload your dataset to get started.")

    # Sidebar for navigation (placeholder for now)
    st.sidebar.title("Navigation")
    options = st.sidebar.radio("Go to", ["Home", "Upload", "EDA", "Preprocessing", "Modeling", "Results"])

if __name__ == "__main__":
    main()
