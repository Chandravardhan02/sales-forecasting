import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
import warnings
import os
warnings.filterwarnings('ignore')

def run_arima(monthly_sales):
    print("Running ARIMA Model...")
    
    # Set date as index
    monthly_sales = monthly_sales.set_index('Month')
    sales = monthly_sales['Sales']
    
    # Check if data is stationary
    result = adfuller(sales)
    print(f"ADF Statistic: {result[0]:.4f}")
    print(f"p-value: {result[1]:.4f}")
    if result[1] < 0.05:
        print("Data is stationary - good for ARIMA")
    else:
        print("Data is not stationary - will difference it")
    
    # Split data - 80% train, 20% test
    train_size = int(len(sales) * 0.8)
    train = sales[:train_size]
    test = sales[train_size:]
    
    print(f"\nTraining on {len(train)} months")
    print(f"Testing on {len(test)} months")
    
    # Build ARIMA model
    model = ARIMA(train, order=(1, 1, 1))
    fitted_model = model.fit()
    
    # Forecast
    forecast = fitted_model.forecast(steps=len(test))
    
    # Calculate MAPE
    mape = abs((test.values - forecast.values) / test.values).mean() * 100
    print(f"\nARIMA MAPE: {mape:.2f}%")
    
    # Plot results
    os.makedirs('charts', exist_ok=True)
    plt.figure(figsize=(12, 5))
    plt.plot(train.index, train.values, label='Training Data', color='steelblue')
    plt.plot(test.index, test.values, label='Actual Sales', color='green')
    plt.plot(test.index, forecast.values, label='ARIMA Forecast', color='red', linestyle='--')
    plt.title('ARIMA Sales Forecast')
    plt.xlabel('Date')
    plt.ylabel('Sales')
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('charts/arima_forecast.png')
    plt.close()
    print("Chart saved: charts/arima_forecast.png")
    
    return mape

if __name__ == "__main__":
    from load_data import load_data
    from eda import run_eda
    df = load_data()
    monthly_sales = run_eda(df)
    run_arima(monthly_sales)