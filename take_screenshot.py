import subprocess
import time
from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from selenium.webdriver.chrome.options import Options

# Start Streamlit in headless mode
print("Starting Streamlit app...")
process = subprocess.Popen(
    ["C:\\Users\\leon\\AppData\\Local\\Programs\\Python\\Python310\\python.exe", "-m", "streamlit", "run", "app.py", "--server.headless", "true", "--server.port", "8501"],
    stdout=subprocess.DEVNULL,
    stderr=subprocess.DEVNULL
)

# Wait for it to start
time.sleep(10)

print("Taking screenshot with Selenium...")
chrome_options = Options()
chrome_options.add_argument("--headless")
chrome_options.add_argument("--window-size=1200,800")
# Add options to bypass issues
chrome_options.add_argument('--no-sandbox')
chrome_options.add_argument('--disable-dev-shm-usage')

try:
    service = Service(ChromeDriverManager().install())
    driver = webdriver.Chrome(service=service, options=chrome_options)
    
    driver.get("http://localhost:8501")
    time.sleep(10)  # wait for elements to load
    
    driver.save_screenshot("results/app_screenshot.png")
    driver.quit()
    print("Screenshot saved to results/app_screenshot.png")
except Exception as e:
    print(f"Error: {e}")

process.terminate()
