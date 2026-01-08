"""
Demand Forecasting & Clustering Platform
=========================================
Main pipeline that orchestrates all components.

Author: Vinyas Naidu Karri

Usage:
    python main.py              # Run full pipeline
    python main.py --data       # Only data preparation
    python main.py --cluster    # Only clustering
    python main.py --forecast   # Only forecasting
"""

import argparse
import time
from datetime import datetime

from src.config import create_directories, BASE_DIR, CLEANED_DATA_FILE
from src.data_preparation import prepare_data, load_cleaned_data
from src.clustering import run_customer_clustering
from src.forecasting import run_forecasting


def print_header():
    """Print project header."""
    print("\n" + "=" * 60)
    print("   DEMAND FORECASTING & CLUSTERING PLATFORM")
    print("=" * 60)
    print(f"   Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"   Project dir: {BASE_DIR}")
    print("=" * 60 + "\n")


def print_section(title: str):
    """Print section header."""
    print("\n" + "━" * 60)
    print(f"  {title}")
    print("━" * 60)


def run_full_pipeline():
    """Run the complete ML pipeline."""
    start_time = time.time()
    print_header()
    
    # Step 1: Data Preparation
    print_section("STEP 1: DATA PREPARATION")
    if CLEANED_DATA_FILE.exists():
        print("Cleaned data already exists. Loading...")
        df = load_cleaned_data()
    else:
        df = prepare_data(save=True)
    
    # Step 2: Customer Clustering
    print_section("STEP 2: CUSTOMER CLUSTERING (RFM + K-Means)")
    rfm = run_customer_clustering(n_clusters=4)
    
    # Step 3: Demand Forecasting
    print_section("STEP 3: DEMAND FORECASTING (Prophet + XGBoost)")
    prophet_model, xgboost_model = run_forecasting(forecast_days=30)
    
    # Summary
    elapsed = time.time() - start_time
    print("\n" + "=" * 60)
    print("   PIPELINE COMPLETE!")
    print("=" * 60)
    print(f"""
   Summary:
   ├── Data: {len(df):,} transactions processed
   ├── Customers: {rfm['CustomerID'].nunique():,} segmented into 4 groups
   ├── Forecasting: 30-day predictions generated
   └── Time elapsed: {elapsed:.1f} seconds

   Output files:
   ├── data/cleaned_retail_data.csv
   ├── outputs/rfm_segments.csv
   ├── outputs/daily_sales.csv
   ├── outputs/model_comparison.csv
   ├── outputs/figures/ (7 visualizations)
   └── outputs/models/ (2 trained models)
    """)
    print("=" * 60 + "\n")


def main():
    """Main entry point with CLI arguments."""
    parser = argparse.ArgumentParser(
        description='Demand Forecasting & Clustering Platform'
    )
    parser.add_argument('--data', action='store_true', 
                        help='Run only data preparation')
    parser.add_argument('--cluster', action='store_true', 
                        help='Run only clustering')
    parser.add_argument('--forecast', action='store_true', 
                        help='Run only forecasting')
    
    args = parser.parse_args()
    
    create_directories()
    
    if args.data:
        print_section("DATA PREPARATION")
        prepare_data(save=True)
    elif args.cluster:
        print_section("CUSTOMER CLUSTERING")
        run_customer_clustering(n_clusters=4)
    elif args.forecast:
        print_section("DEMAND FORECASTING")
        run_forecasting(forecast_days=30)
    else:
        # Run full pipeline
        run_full_pipeline()


if __name__ == "__main__":
    main()