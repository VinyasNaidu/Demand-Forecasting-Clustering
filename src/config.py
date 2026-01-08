"""
Configuration file for Demand Forecasting & Clustering Platform
All paths, constants, and settings defined here.
"""

from pathlib import Path

# =============================================================================
# PATHS
# =============================================================================
BASE_DIR = Path("/Users/vinyasnaidukarri/Documents/Projects/Forcasting")
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
MODELS_DIR = OUTPUT_DIR / "models"

# Data files
RAW_DATA_FILE = DATA_DIR / "Online Retail.xlsx"
CLEANED_DATA_FILE = DATA_DIR / "cleaned_retail_data.csv"

# =============================================================================
# CREATE DIRECTORIES
# =============================================================================
def create_directories():
    """Create all necessary directories if they don't exist."""
    for directory in [OUTPUT_DIR, FIGURES_DIR, MODELS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
    print("✅ All directories created")

# =============================================================================
# TEST CONFIG
# =============================================================================
if __name__ == "__main__":
    print(f"Base directory: {BASE_DIR}")
    print(f"Data directory: {DATA_DIR}")
    print(f"Raw data file: {RAW_DATA_FILE}")
    print(f"File exists: {RAW_DATA_FILE.exists()}")
    create_directories()