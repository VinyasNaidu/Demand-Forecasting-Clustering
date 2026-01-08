"""
Data Preparation Module
=======================
Functions for loading, cleaning, and feature engineering.
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.append(str(Path(__file__).parent.parent))

from src.config import RAW_DATA_FILE, CLEANED_DATA_FILE


def load_raw_data(filepath: Path = RAW_DATA_FILE) -> pd.DataFrame:
    """Load raw Excel data."""
    print(f"Loading data from: {filepath}")
    df = pd.read_excel(filepath)
    print(f"✅ Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw data by removing:
    - Missing CustomerID
    - Cancelled orders (InvoiceNo starts with 'C')
    - Negative/zero quantities
    - Negative/zero prices
    - Non-product stock codes
    - Duplicates
    """
    original_rows = len(df)
    print(f"\nCleaning data...")
    print(f"Original rows: {original_rows:,}")
    
    # 1. Remove missing CustomerID
    df = df.dropna(subset=['CustomerID'])
    print(f"  After removing missing CustomerID: {len(df):,}")
    
    # 2. Remove cancelled orders
    df['InvoiceNo'] = df['InvoiceNo'].astype(str)
    df = df[~df['InvoiceNo'].str.startswith('C')]
    print(f"  After removing cancelled orders: {len(df):,}")
    
    # 3. Remove negative/zero quantities
    df = df[df['Quantity'] > 0]
    print(f"  After removing invalid quantities: {len(df):,}")
    
    # 4. Remove negative/zero prices
    df = df[df['UnitPrice'] > 0]
    print(f"  After removing invalid prices: {len(df):,}")
    
    # 5. Remove non-product stock codes
    invalid_codes = ['POST', 'POSTAGE', 'DOT', 'BANK CHARGES', 'D', 'C2', 
                     'M', 'PADS', 'CRUK', 'S', 'AMAZONFEE', 'B']
    df = df[~df['StockCode'].astype(str).str.upper().isin(invalid_codes)]
    print(f"  After removing non-product codes: {len(df):,}")
    
    # 6. Remove duplicates
    df = df.drop_duplicates()
    print(f"  After removing duplicates: {len(df):,}")
    
    # Fix data types
    df['CustomerID'] = df['CustomerID'].astype(int)
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    
    final_rows = len(df)
    print(f"\n✅ Cleaning complete!")
    print(f"   Removed: {original_rows - final_rows:,} rows ({(original_rows - final_rows) / original_rows * 100:.1f}%)")
    print(f"   Final: {final_rows:,} rows")
    
    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features for analysis."""
    print("\nAdding features...")
    
    # Revenue
    df['TotalAmount'] = df['Quantity'] * df['UnitPrice']
    
    # Date features
    df['Date'] = df['InvoiceDate'].dt.date
    df['Year'] = df['InvoiceDate'].dt.year
    df['Month'] = df['InvoiceDate'].dt.month
    df['Day'] = df['InvoiceDate'].dt.day
    df['DayOfWeek'] = df['InvoiceDate'].dt.dayofweek
    df['DayName'] = df['InvoiceDate'].dt.day_name()
    df['Hour'] = df['InvoiceDate'].dt.hour
    df['WeekOfYear'] = df['InvoiceDate'].dt.isocalendar().week.astype(int)
    df['IsWeekend'] = df['DayOfWeek'].isin([5, 6]).astype(int)
    
    print("✅ Features added: TotalAmount, Date, Year, Month, Day, DayOfWeek, DayName, Hour, WeekOfYear, IsWeekend")
    
    return df


def prepare_data(save: bool = True) -> pd.DataFrame:
    """
    Main function: Load, clean, add features, and optionally save.
    """
    # Load
    df = load_raw_data()
    
    # Clean
    df = clean_data(df)
    
    # Add features
    df = add_features(df)
    
    # Save
    if save:
        df.to_csv(CLEANED_DATA_FILE, index=False)
        print(f"\n✅ Saved to: {CLEANED_DATA_FILE}")
    
    return df


def load_cleaned_data() -> pd.DataFrame:
    """Load the cleaned dataset."""
    if not CLEANED_DATA_FILE.exists():
        raise FileNotFoundError(f"Cleaned data not found. Run prepare_data() first.")
    
    df = pd.read_csv(CLEANED_DATA_FILE)
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    df['Date'] = pd.to_datetime(df['Date'])
    print(f"✅ Loaded cleaned data: {df.shape[0]:,} rows")
    return df


# =============================================================================
# RUN DIRECTLY
# =============================================================================
if __name__ == "__main__":
    df = prepare_data(save=True)
    print(f"\nFinal shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")