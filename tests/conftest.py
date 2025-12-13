import pytest
import subprocess
import time
import os
import signal

@pytest.fixture(scope="session")
def streamlit_app():
    """Start Streamlit app for testing."""
    # Use a specific port for testing to avoid conflicts
    port = 8599
    
    # Start the Streamlit app in a background process
    import sys
    process = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.port", str(port), "--server.headless", "true"],
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        preexec_fn=os.setsid  # To allow killing the process group
    )

    # Wait for the app to start
    # In a real scenario, we might want to poll the URL or check stdout
    time.sleep(5) 
    
    base_url = f"http://localhost:{port}"
    
    yield base_url
    
    # Teardown: Kill the process group
    os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    process.wait()
