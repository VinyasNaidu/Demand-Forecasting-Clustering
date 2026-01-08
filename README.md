# Demand Forecasting & Customer Segmentation Platform

A production-ready machine learning pipeline for retail demand forecasting and customer segmentation using Python, XGBoost, Prophet, and Scikit-learn.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-orange.svg)
![Prophet](https://img.shields.io/badge/Prophet-1.1-green.svg)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3-yellow.svg)

---

## Table of Contents

- [Project Overview](#project-overview)
- [Business Problem](#business-problem)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Methodology](#methodology)
  - [Data Preparation](#1-data-preparation)
  - [Customer Segmentation](#2-customer-segmentation-rfm--k-means)
  - [Demand Forecasting](#3-demand-forecasting)
- [Results](#results)
- [Visualizations](#visualizations)
- [Model Performance](#model-performance)
- [Key Insights](#key-insights)
- [Future Improvements](#future-improvements)
- [Author](#author)

---

## Project Overview

This project implements an end-to-end machine learning pipeline for a retail business that:

1. **Segments customers** using RFM (Recency, Frequency, Monetary) analysis and K-Means clustering
2. **Forecasts demand** using both traditional time series (Prophet) and machine learning (XGBoost) approaches
3. **Provides actionable insights** for inventory planning and marketing strategies

The pipeline is designed to be **modular**, **reproducible**, and **production-ready**, following software engineering best practices.

---

## Business Problem

Retail businesses face two critical challenges:

1. **Customer Understanding**: Who are our best customers? Who is at risk of churning? How should we target different customer segments?

2. **Demand Planning**: How much inventory should we stock? What will our revenue look like next month? How do we avoid stockouts or overstocking?

This project addresses both challenges through data-driven machine learning solutions.

---

## Key Features

- **Automated Data Pipeline**: Raw data → Cleaned data → Features → Models → Predictions
- **Customer Segmentation**: RFM analysis with K-Means clustering into 4 actionable segments
- **Dual Forecasting Approach**: Compare Prophet (time series) vs XGBoost (ML) performance
- **Feature Engineering**: Lag features, rolling averages, temporal features
- **Modular Architecture**: Each component can be run independently
- **Visualization Suite**: 7+ publication-ready charts
- **Model Persistence**: Trained models saved for production deployment

---

## Tech Stack

| Category | Technologies |
|----------|--------------|
| **Language** | Python 3.9+ |
| **ML/Forecasting** | XGBoost, Prophet, Scikit-learn |
| **Data Processing** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Model Persistence** | Joblib |
| **Development** | VS Code, Jupyter Notebooks |

---

## Project Structure

```
demand-forecasting-project/
│
├── data/
│   ├── Online Retail.xlsx          # Raw dataset (541,909 transactions)
│   └── cleaned_retail_data.csv     # Processed dataset (391,150 transactions)
│
├── notebooks/
│   └── 01_data_exploration.ipynb   # Exploratory data analysis
│
├── src/
│   ├── __init__.py                 # Package initializer
│   ├── config.py                   # Configuration and paths
│   ├── data_preparation.py         # Data cleaning & feature engineering
│   ├── clustering.py               # Customer segmentation (RFM + K-Means)
│   └── forecasting.py              # Prophet & XGBoost models
│
├── outputs/
│   ├── figures/                    # All visualizations
│   │   ├── elbow_curve.png
│   │   ├── customer_clusters.png
│   │   ├── segment_distribution.png
│   │   ├── prophet_forecast.png
│   │   ├── xgboost_forecast.png
│   │   ├── xgboost_feature_importance.png
│   │   └── model_comparison.png
│   ├── models/                     # Trained models
│   │   ├── prophet_model.pkl
│   │   └── xgboost_model.pkl
│   ├── rfm_segments.csv            # Customer segments
│   ├── daily_sales.csv             # Aggregated daily sales
│   └── model_comparison.csv        # Model metrics
│
├── main.py                         # Main pipeline orchestrator
├── requirements.txt                # Dependencies
└── README.md                       # Project documentation
```

---

## Installation

### Prerequisites
- Python 3.9 or higher
- pip (Python package manager)
- Git

### Steps

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/demand-forecasting-project.git
cd demand-forecasting-project
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **For Mac users (XGBoost dependency)**
```bash
brew install libomp
```

5. **Download the dataset**
- Download from [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/Online+Retail)
- Place `Online Retail.xlsx` in the `data/` folder

---

## Usage

### Run Full Pipeline
```bash
python main.py
```

### Run Individual Components
```bash
python main.py --data       # Data preparation only
python main.py --cluster    # Customer clustering only
python main.py --forecast   # Demand forecasting only
```

### Run as Modules
```bash
python -m src.data_preparation
python -m src.clustering
python -m src.forecasting
```

---

## Dataset

**Source**: [UCI Online Retail Dataset](https://archive.ics.uci.edu/ml/datasets/Online+Retail)

This is a transactional dataset containing all purchases from a UK-based online retail company between December 2010 and December 2011.

### Raw Data Statistics
| Metric | Value |
|--------|-------|
| Total Transactions | 541,909 |
| Date Range | Dec 2010 - Dec 2011 |
| Countries | 38 |
| Unique Products | 4,070 |
| Unique Customers | 4,372 |

### Data Schema
| Column | Description | Type |
|--------|-------------|------|
| InvoiceNo | Invoice number (C prefix = cancellation) | String |
| StockCode | Product code | String |
| Description | Product name | String |
| Quantity | Quantity purchased | Integer |
| InvoiceDate | Transaction timestamp | DateTime |
| UnitPrice | Price per unit (£) | Float |
| CustomerID | Customer identifier | Integer |
| Country | Customer's country | String |

---

## Methodology

### 1. Data Preparation

**File**: `src/data_preparation.py`

#### Data Quality Issues Identified
| Issue | Count | Action |
|-------|-------|--------|
| Missing CustomerID | 135,080 (24.9%) | Removed |
| Cancelled Orders | 9,288 | Removed |
| Negative Quantities | 10,624 | Removed |
| Invalid Prices (≤0) | 2,517 | Removed |
| Non-product Codes | 1,547 | Removed |
| Duplicates | 5,268 | Removed |

**Final Clean Dataset**: 391,150 transactions (72.2% retained)

#### Feature Engineering
```python
# Revenue calculation
TotalAmount = Quantity × UnitPrice

# Temporal features
Year, Month, Day, DayOfWeek, Hour, WeekOfYear, IsWeekend

# For forecasting (lag features)
Revenue_Lag_1, Revenue_Lag_7, Revenue_Lag_14
Revenue_Rolling_7, Revenue_Rolling_14
```

---

### 2. Customer Segmentation (RFM + K-Means)

**File**: `src/clustering.py`

#### RFM Analysis
RFM is a customer segmentation technique based on:
- **Recency (R)**: Days since last purchase
- **Frequency (F)**: Total number of orders
- **Monetary (M)**: Total amount spent

```python
# RFM Calculation
rfm = df.groupby('CustomerID').agg({
    'InvoiceDate': lambda x: (reference_date - x.max()).days,  # Recency
    'InvoiceNo': 'nunique',                                     # Frequency
    'TotalAmount': 'sum'                                        # Monetary
})
```

#### K-Means Clustering
- **Algorithm**: K-Means with k=4 clusters
- **Feature Scaling**: StandardScaler (z-score normalization)
- **Optimal k Selection**: Elbow method

#### Customer Segments
| Segment | Customers | Avg Recency | Avg Frequency | Avg Monetary |
|---------|-----------|-------------|---------------|--------------|
| **Champions** | 13 | 7 days | 82 orders | £125,712 |
| **Loyal Customers** | 210 | 15 days | 22 orders | £12,241 |
| **Potential Loyalists** | 3,045 | 44 days | 4 orders | £1,323 |
| **At Risk** | 1,066 | 249 days | 2 orders | £474 |

---

### 3. Demand Forecasting

**File**: `src/forecasting.py`

#### Approach 1: Prophet (Time Series)

[Prophet](https://facebook.github.io/prophet/) is Facebook's time series forecasting tool designed for business data with strong seasonality.

```python
model = Prophet(
    yearly_seasonality=True,
    weekly_seasonality=True,
    daily_seasonality=False,
    seasonality_mode='multiplicative'
)
```

**Strengths**:
- Handles missing data and outliers
- Captures weekly/yearly seasonality automatically
- Provides uncertainty intervals

#### Approach 2: XGBoost (Machine Learning)

[XGBoost](https://xgboost.readthedocs.io/) is a gradient boosting algorithm that treats forecasting as a regression problem.

```python
model = XGBRegressor(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=42
)
```

**Features Used**:
- Temporal: DayOfWeek, Month, Day, WeekOfYear, IsWeekend, DayOfYear
- Lag: Revenue_Lag_1, Revenue_Lag_7, Revenue_Lag_14
- Rolling: Revenue_Rolling_7, Revenue_Rolling_14

**Strengths**:
- Captures complex non-linear relationships
- Leverages lagged features (yesterday's sales predict today)
- Feature importance interpretation

---

## Results

### Data Processing Results
- **Input**: 541,909 raw transactions
- **Output**: 391,150 cleaned transactions
- **Data Quality**: 27.8% of records cleaned/removed
- **Time Period**: 373 days of sales data

### Clustering Results
- **Customers Segmented**: 4,334
- **Segments Created**: 4 (Champions, Loyal, Potential Loyalists, At Risk)
- **Algorithm**: K-Means (k=4)

### Forecasting Results
- **Forecast Horizon**: 30 days
- **Best Model**: XGBoost (27.35% MAPE vs Prophet's 45.53%)
- **Models Saved**: 2 (.pkl format)

---

## Visualizations

### 1. Elbow Curve (Optimal Clusters)
![Elbow Curve](outputs/figures/elbow_curve.png)
*The elbow method helps determine the optimal number of clusters. We selected k=4 based on the diminishing returns after this point.*

### 2. Customer Segments Scatter Plot
![Customer Clusters](outputs/figures/customer_clusters.png)
*Visualization of customer segments across Recency, Frequency, and Monetary dimensions.*

### 3. Segment Distribution
![Segment Distribution](outputs/figures/segment_distribution.png)
*Distribution of customers across the four segments.*

### 4. Prophet Forecast
![Prophet Forecast](outputs/figures/prophet_forecast.png)
*Prophet's 30-day forecast with confidence intervals.*

### 5. XGBoost Forecast
![XGBoost Forecast](outputs/figures/xgboost_forecast.png)
*XGBoost's 30-day forecast compared to actual values.*

### 6. Feature Importance
![Feature Importance](outputs/figures/xgboost_feature_importance.png)
*XGBoost feature importance showing which variables drive predictions.*

### 7. Model Comparison
![Model Comparison](outputs/figures/model_comparison.png)
*Side-by-side comparison of Prophet and XGBoost performance.*

---

## Model Performance

### Forecasting Metrics (30-day Test Period)

| Metric | Prophet | XGBoost | Winner |
|--------|---------|---------|--------|
| **MAE** | £19,556 | £14,482 | XGBoost |
| **RMSE** | £31,611 | £28,978 | XGBoost |
| **MAPE** | 45.53% | 27.35% | XGBoost |

### Interpretation
- **MAE (Mean Absolute Error)**: On average, XGBoost predictions are £14,482 off from actual values
- **RMSE (Root Mean Squared Error)**: Penalizes larger errors more heavily
- **MAPE (Mean Absolute Percentage Error)**: XGBoost is ~27% off on average, Prophet ~46%

### Why XGBoost Won
1. **Lag features are powerful**: Yesterday's revenue strongly predicts today's
2. **Rolling averages smooth noise**: 7-day and 14-day averages capture trends
3. **Limited data**: With only 305 days, ML models with feature engineering outperform pure time series

---

## Key Insights

### Customer Insights
1. **Champions (13 customers, 0.3%)** generate disproportionate revenue - focus on retention
2. **At Risk segment (1,066 customers, 25%)** haven't purchased in 249+ days - target with win-back campaigns
3. **Potential Loyalists (3,045 customers, 70%)** are the growth opportunity - increase purchase frequency

### Forecasting Insights
1. **Lag features dominate**: Previous day's revenue is the strongest predictor
2. **Weekly patterns exist**: Sales vary significantly by day of week
3. **XGBoost outperforms Prophet**: When you have strong autocorrelation, ML approaches excel

### Business Recommendations
1. **Inventory Planning**: Use XGBoost forecasts for 30-day inventory decisions
2. **Marketing**: Create targeted campaigns for each customer segment
3. **Retention**: Prioritize Champions and Loyal Customers with VIP programs
4. **Win-back**: Design re-engagement campaigns for At Risk segment

---

## Future Improvements

### Short-term
- [ ] Add LightGBM for comparison
- [ ] Implement hierarchical clustering for products
- [ ] Add cross-validation for more robust evaluation
- [ ] Create interactive dashboard (Streamlit/Dash)

### Long-term
- [ ] Deploy models as REST API (FastAPI/Flask)
- [ ] Set up automated retraining pipeline (Airflow/Prefect)
- [ ] Migrate to Databricks for scalability
- [ ] Add real-time forecasting capabilities
- [ ] Integrate with inventory management system

---

## Lessons Learned

1. **Data Quality is Critical**: 28% of raw data had issues - always explore first
2. **Feature Engineering Matters**: Lag features dramatically improved XGBoost
3. **Compare Multiple Approaches**: Prophet vs XGBoost gave different results
4. **Modular Code Pays Off**: Easy to test, debug, and extend individual components

---

## References

- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Prophet Documentation](https://facebook.github.io/prophet/)
- [Scikit-learn User Guide](https://scikit-learn.org/stable/user_guide.html)
- [RFM Analysis Overview](https://www.investopedia.com/terms/r/rfm-recency-frequency-monetary-value.asp)
- [UCI Online Retail Dataset](https://archive.ics.uci.edu/ml/datasets/Online+Retail)

---

## Author

**Vinyas Naidu Karri**

- GitHub: [github.com/vinyasnaidukarri](https://github.com/vinyasnaidukarri)
- LinkedIn: [linkedin.com/in/vinyasnaidukarri](https://linkedin.com/in/vinyasnaidukarri)

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

*Built with ❤️ for data science portfolio*