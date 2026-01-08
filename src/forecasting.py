"""
Forecasting Module
==================
Demand forecasting using Prophet (time series) and XGBoost (ML).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from prophet import Prophet
import joblib
import warnings
import sys
from pathlib import Path

warnings.filterwarnings('ignore')
sys.path.append(str(Path(__file__).parent.parent))

from src.config import CLEANED_DATA_FILE, FIGURES_DIR, MODELS_DIR, create_directories


def load_data() -> pd.DataFrame:
    """Load cleaned data."""
    df = pd.read_csv(CLEANED_DATA_FILE)
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    df['Date'] = pd.to_datetime(df['Date'])
    return df


def prepare_daily_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate data to daily sales."""
    print("Preparing daily sales data...")
    
    daily = df.groupby('Date').agg({
        'TotalAmount': 'sum',
        'Quantity': 'sum',
        'InvoiceNo': 'nunique',
        'CustomerID': 'nunique'
    }).reset_index()
    
    daily.columns = ['Date', 'Revenue', 'Quantity', 'Transactions', 'Customers']
    daily = daily.sort_values('Date').reset_index(drop=True)
    
    print(f"✅ Daily sales: {len(daily)} days")
    print(f"   Date range: {daily['Date'].min().date()} to {daily['Date'].max().date()}")
    
    return daily


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time-based features for XGBoost."""
    df = df.copy()
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['WeekOfYear'] = df['Date'].dt.isocalendar().week.astype(int)
    df['IsWeekend'] = df['DayOfWeek'].isin([5, 6]).astype(int)
    df['DayOfYear'] = df['Date'].dt.dayofyear
    
    # Lag features
    for lag in [1, 7, 14]:
        df[f'Revenue_Lag_{lag}'] = df['Revenue'].shift(lag)
    
    # Rolling features
    df['Revenue_Rolling_7'] = df['Revenue'].rolling(window=7).mean()
    df['Revenue_Rolling_14'] = df['Revenue'].rolling(window=14).mean()
    
    return df


# =============================================================================
# PROPHET MODEL
# =============================================================================
def train_prophet(daily: pd.DataFrame, forecast_days: int = 30):
    """Train Prophet model and forecast."""
    print("\n" + "="*50)
    print("PROPHET MODEL")
    print("="*50)
    
    # Prepare data for Prophet (requires 'ds' and 'y' columns)
    prophet_df = daily[['Date', 'Revenue']].copy()
    prophet_df.columns = ['ds', 'y']
    
    # Split data
    train_size = len(prophet_df) - forecast_days
    train = prophet_df.iloc[:train_size]
    test = prophet_df.iloc[train_size:]
    
    print(f"Training period: {train['ds'].min().date()} to {train['ds'].max().date()}")
    print(f"Testing period: {test['ds'].min().date()} to {test['ds'].max().date()}")
    
    # Train model
    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode='multiplicative'
    )
    model.fit(train)
    
    # Forecast
    future = model.make_future_dataframe(periods=forecast_days)
    forecast = model.predict(future)
    
    # Get predictions for test period
    predictions = forecast.iloc[train_size:]['yhat'].values
    actuals = test['y'].values
    
    # Metrics
    mae = mean_absolute_error(actuals, predictions)
    rmse = np.sqrt(mean_squared_error(actuals, predictions))
    mape = np.mean(np.abs((actuals - predictions) / actuals)) * 100
    
    print(f"\n📊 Prophet Performance:")
    print(f"   MAE:  £{mae:,.2f}")
    print(f"   RMSE: £{rmse:,.2f}")
    print(f"   MAPE: {mape:.2f}%")
    
    # Plot
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(train['ds'], train['y'], label='Training Data', color='#2E86AB')
    ax.plot(test['ds'], test['y'], label='Actual', color='#C73E1D', linewidth=2)
    ax.plot(test['ds'], predictions, label='Prophet Forecast', color='#F18F01', linestyle='--', linewidth=2)
    ax.fill_between(test['ds'], 
                    forecast.iloc[train_size:]['yhat_lower'], 
                    forecast.iloc[train_size:]['yhat_upper'], 
                    alpha=0.2, color='#F18F01')
    ax.set_xlabel('Date')
    ax.set_ylabel('Revenue (£)')
    ax.set_title('Prophet Forecast vs Actual Revenue')
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'prophet_forecast.png', dpi=150)
    plt.close()
    print(f"✅ Saved: prophet_forecast.png")
    
    # Save model
    joblib.dump(model, MODELS_DIR / 'prophet_model.pkl')
    print(f"✅ Saved: prophet_model.pkl")
    
    return model, {'MAE': mae, 'RMSE': rmse, 'MAPE': mape}


# =============================================================================
# XGBOOST MODEL
# =============================================================================
def train_xgboost(daily: pd.DataFrame, forecast_days: int = 30):
    """Train XGBoost model for demand forecasting."""
    print("\n" + "="*50)
    print("XGBOOST MODEL")
    print("="*50)
    
    # Add features
    df = add_time_features(daily)
    
    # Drop rows with NaN (from lag features)
    df = df.dropna()
    
    # Features and target
    feature_cols = ['DayOfWeek', 'Month', 'Day', 'WeekOfYear', 'IsWeekend', 'DayOfYear',
                    'Revenue_Lag_1', 'Revenue_Lag_7', 'Revenue_Lag_14',
                    'Revenue_Rolling_7', 'Revenue_Rolling_14']
    
    X = df[feature_cols]
    y = df['Revenue']
    
    # Split data (keep time order)
    train_size = len(df) - forecast_days
    X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
    y_train, y_test = y.iloc[:train_size], y.iloc[train_size:]
    dates_test = df['Date'].iloc[train_size:]
    
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    
    # Train model
    model = XGBRegressor(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # Predictions
    predictions = model.predict(X_test)
    
    # Metrics
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mape = np.mean(np.abs((y_test.values - predictions) / y_test.values)) * 100
    r2 = r2_score(y_test, predictions)
    
    print(f"\n📊 XGBoost Performance:")
    print(f"   MAE:  £{mae:,.2f}")
    print(f"   RMSE: £{rmse:,.2f}")
    print(f"   MAPE: {mape:.2f}%")
    print(f"   R²:   {r2:.4f}")
    
    # Plot
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(dates_test, y_test, label='Actual', color='#C73E1D', linewidth=2)
    ax.plot(dates_test, predictions, label='XGBoost Forecast', color='#2E86AB', linestyle='--', linewidth=2)
    ax.set_xlabel('Date')
    ax.set_ylabel('Revenue (£)')
    ax.set_title('XGBoost Forecast vs Actual Revenue')
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'xgboost_forecast.png', dpi=150)
    plt.close()
    print(f"✅ Saved: xgboost_forecast.png")
    
    # Feature importance
    fig, ax = plt.subplots(figsize=(10, 6))
    importance = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=True)
    
    ax.barh(importance['Feature'], importance['Importance'], color='#2E86AB')
    ax.set_xlabel('Importance')
    ax.set_title('XGBoost Feature Importance')
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'xgboost_feature_importance.png', dpi=150)
    plt.close()
    print(f"✅ Saved: xgboost_feature_importance.png")
    
    # Save model
    joblib.dump(model, MODELS_DIR / 'xgboost_model.pkl')
    print(f"✅ Saved: xgboost_model.pkl")
    
    return model, {'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}


# =============================================================================
# MODEL COMPARISON
# =============================================================================
def compare_models(prophet_metrics: dict, xgboost_metrics: dict):
    """Compare model performance."""
    print("\n" + "="*50)
    print("MODEL COMPARISON")
    print("="*50)
    
    comparison = pd.DataFrame({
        'Metric': ['MAE', 'RMSE', 'MAPE'],
        'Prophet': [prophet_metrics['MAE'], prophet_metrics['RMSE'], prophet_metrics['MAPE']],
        'XGBoost': [xgboost_metrics['MAE'], xgboost_metrics['RMSE'], xgboost_metrics['MAPE']]
    })
    
    print(comparison.to_string(index=False))
    
    # Save comparison
    comparison.to_csv(FIGURES_DIR.parent / 'model_comparison.csv', index=False)
    
    # Plot comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(comparison))
    width = 0.35
    
    ax.bar(x - width/2, comparison['Prophet'], width, label='Prophet', color='#F18F01')
    ax.bar(x + width/2, comparison['XGBoost'], width, label='XGBoost', color='#2E86AB')
    
    ax.set_ylabel('Value')
    ax.set_title('Model Comparison')
    ax.set_xticks(x)
    ax.set_xticklabels(comparison['Metric'])
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / 'model_comparison.png', dpi=150)
    plt.close()
    print(f"✅ Saved: model_comparison.png")


# =============================================================================
# MAIN FUNCTION
# =============================================================================
def run_forecasting(forecast_days: int = 30):
    """Run complete forecasting pipeline."""
    create_directories()
    
    # Load and prepare data
    df = load_data()
    daily = prepare_daily_sales(df)
    
    # Save daily sales
    daily.to_csv(FIGURES_DIR.parent / 'daily_sales.csv', index=False)
    print(f"✅ Saved: daily_sales.csv")
    
    # Train models
    prophet_model, prophet_metrics = train_prophet(daily, forecast_days)
    xgboost_model, xgboost_metrics = train_xgboost(daily, forecast_days)
    
    # Compare
    compare_models(prophet_metrics, xgboost_metrics)
    
    return prophet_model, xgboost_model


# =============================================================================
# RUN DIRECTLY
# =============================================================================
if __name__ == "__main__":
    prophet_model, xgboost_model = run_forecasting(forecast_days=30)
    print("\n Forecasting complete!")