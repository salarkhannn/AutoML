import pytest
from playwright.sync_api import Page, expect

def test_app_loads(streamlit_app, page: Page):
    """Test that the app loads successfully."""
    page.goto(streamlit_app)
    
    # Check for the main title (Updated to match config)
    expect(page.get_by_role("heading", name="AutoML System for Classification")).to_be_visible()

def test_load_sample_dataset(streamlit_app, page: Page):
    """Test loading the sample dataset."""
    page.goto(streamlit_app)
    
    # Click on "Use Sample Dataset" radio
    # Streamlit radio buttons can be tricky. We might need to click the label.
    page.get_by_text("Use Sample Dataset").click()
    
    # Click the load button
    page.get_by_role("button", name="Load Sample Dataset").click()
    
    # Check for success message or dataset overview
    # The new app shows "Dataset Overview" header
    expect(page.get_by_role("heading", name="Dataset Overview")).to_be_visible()

def test_navigation_to_preprocessing(streamlit_app, page: Page):
    """Test navigating to the preprocessing page."""
    page.goto(streamlit_app)
    
    # Load data first
    page.get_by_text("Use Sample Dataset").click()
    page.get_by_role("button", name="Load Sample Dataset").click()
    
    # Navigate to Preprocessing
    page.get_by_role("radiogroup", name="Go to").get_by_text("Preprocessing").click()
    
    # Check header (Updated)
    expect(page.get_by_role("heading", name="Data Preprocessing")).to_be_visible()

def test_preprocessing_flow(streamlit_app, page: Page):
    """Test applying preprocessing."""
    page.goto(streamlit_app)
    
    # Setup data
    page.get_by_text("Use Sample Dataset").click()
    page.get_by_role("button", name="Load Sample Dataset").click()
    
    # Go to Preprocessing
    page.get_by_role("radiogroup", name="Go to").get_by_text("Preprocessing").click()
    
    # Wait for inspection to run (it runs automatically on page load)
    # Check for "Missing Values" header if it appears
    # Or just check for the "Apply Preprocessing" button
    
    # Click Apply Preprocessing (Updated button name)
    page.get_by_role("button", name="Apply Preprocessing").click()
    
    # Check for error
    if page.get_by_text("Preprocessing failed:").is_visible():
        # Get the full text
        error_text = page.locator(".stAlert").first.text_content()
        raise Exception(f"App Error: {error_text}")

    # Check for success (persistent message)
    expect(page.get_by_text("Data is ready for modeling.")).to_be_visible(timeout=30000)

def test_model_training_flow(streamlit_app, page: Page):
    """Test model training workflow."""
    page.goto(streamlit_app)
    
    # 1. Load Data
    page.get_by_text("Use Sample Dataset").click()
    page.get_by_role("button", name="Load Sample Dataset").click()
    
    # 2. Preprocessing (Required before modeling)
    page.get_by_role("radiogroup", name="Go to").get_by_text("Preprocessing").click()
    page.get_by_role("button", name="Apply Preprocessing").click()
    expect(page.get_by_text("Data is ready for modeling.")).to_be_visible(timeout=30000)
    
    # 3. Modeling
    page.get_by_role("radiogroup", name="Go to").get_by_text("Modeling").click()
    
    # Check header
    expect(page.get_by_role("heading", name="Model Training")).to_be_visible()
    
    # Select models (default all selected).
    # Uncheck tuning if it exists to be fast (it defaults to false in new app code)
    
    # Click Train Models
    page.get_by_role("button", name="Train Models").click()
    
    # Check for success
    expect(page.get_by_text("Training Complete")).to_be_visible(timeout=60000)
    
    # Verify results summary
    expect(page.get_by_role("heading", name="Results Summary")).to_be_visible()
