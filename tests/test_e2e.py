import pytest
from playwright.sync_api import Page, expect

def test_app_loads(streamlit_app, page: Page):
    """Test that the app loads successfully."""
    page.goto(streamlit_app)
    
    # Check for the main title
    expect(page.get_by_role("heading", name="AutoML System for Classification")).to_be_visible()

def test_load_sample_dataset(streamlit_app, page: Page):
    """Test loading the sample dataset."""
    page.goto(streamlit_app)
    
    # Click on "Use Sample Dataset"
    page.get_by_text("Use Sample Dataset").click()
    
    # Click the load button
    page.get_by_role("button", name="Load Sample Dataset").click()
    
    # Check for success message
    expect(page.get_by_text("Sample dataset loaded: Loan Classification")).to_be_visible()
    
    # Check that dataset overview appears
    expect(page.get_by_role("heading", name="Dataset Overview", level=2)).to_be_visible()

def test_navigation_to_preprocessing(streamlit_app, page: Page):
    """Test navigating to the preprocessing page."""
    page.goto(streamlit_app)
    
    # Load data first (state might persist if not carefully managed, but for simplicity we reload)
    # Streamlit session state is per-session (browser context), so we need to load data again
    # or rely on the fact that we are in the same browser context if reusing 'page' but pytest-playwright 
    # gives a fresh context per test usually.
    
    page.get_by_text("Use Sample Dataset").click()
    page.get_by_role("button", name="Load Sample Dataset").click()
    
    # Navigate to Preprocessing
    # Streamlit sidebar navigation
    page.get_by_role("radiogroup", name="Go to").get_by_text("Preprocessing").click()
    
    # Check header
    expect(page.get_by_role("heading", name="Issue Detection & Data Quality")).to_be_visible()

def test_preprocessing_flow(streamlit_app, page: Page):
    """Test applying preprocessing."""
    page.goto(streamlit_app)
    
    # Setup data
    page.get_by_text("Use Sample Dataset").click()
    page.get_by_role("button", name="Load Sample Dataset").click()
    
    # Go to Preprocessing
    page.get_by_role("radiogroup", name="Go to").get_by_text("Preprocessing").click()
    
    # Wait for issue detection
    expect(page.get_by_text("Missing Values Issues")).to_be_visible()
    
    # Click Apply Preprocessing (scroll down might be needed, but playwright handles visibility)
    page.get_by_role("button", name="Apply Preprocessing & Prepare Data").click()
    
    # Check for potential errors
    if page.get_by_text("Error during preprocessing").is_visible():
        error_msg = page.get_by_text("Error during preprocessing").text_content()
        raise Exception(f"Preprocessing failed: {error_msg}")
        
    if page.get_by_text("Please select a target column").is_visible():
        raise Exception("Target column not selected")

    # Check for success (check for results section which persists)
    expect(page.get_by_role("heading", name="Preprocessing Results")).to_be_visible(timeout=30000)

def test_model_training_flow(streamlit_app, page: Page):
    """Test model training workflow."""
    page.goto(streamlit_app)
    
    # 1. Load Data
    page.get_by_text("Use Sample Dataset").click()
    page.get_by_role("button", name="Load Sample Dataset").click()
    
    # 2. Preprocessing (Required before modeling)
    page.get_by_role("radiogroup", name="Go to").get_by_text("Preprocessing").click()
    page.get_by_role("button", name="Apply Preprocessing & Prepare Data").click()
    expect(page.get_by_role("heading", name="Preprocessing Results")).to_be_visible(timeout=30000)
    
    # 3. Modeling
    page.get_by_role("radiogroup", name="Go to").get_by_text("Modeling").click()
    
    # Check header
    expect(page.get_by_role("heading", name="Model Training & Hyperparameter Optimization")).to_be_visible()
    
    # Uncheck "Enable Hyperparameter Tuning" to speed up test
    # Streamlit creates a label that wraps the checkbox input
    # Using click() on the text is often more robust for Streamlit custom inputs than uncheck()
    page.get_by_text("Enable Hyperparameter Tuning").click()
    
    # Also just select one fast model to be safe (Logistic Regression)
    # The multiselect "Choose models:" defaults to multiple.
    # We can try to clear it or just let it run if HPO is off.
    # With HPO off, training should be fast even for 3 models on small data.
    
    # Click Train Models
    page.get_by_role("button", name="Train Models").click()
    
    # Check for success
    # Training might take some time
    expect(page.get_by_role("heading", name="Training Results")).to_be_visible(timeout=60000)
    
    # Verify a model result exists (e.g. "Detailed Model Results")
    expect(page.get_by_text("Detailed Model Results")).to_be_visible()
