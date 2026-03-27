import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
import warnings
import os
warnings.filterwarnings('ignore')

def run_prophet(monthly_sales):
    print("Running Prophet Model...")
    
    # Prophet needs columns named 'ds' and 'y'
    prophet_df = monthly_sales.rename(columns={'Month': 'ds', 'Sales': 'y'})
    
    # Split data - 80% train, 20% test
    train_size = int(len(prophet_df) * 0.8)
    train = prophet_df[:train_size]
    test = prophet_df[train_size:]
    
    print(f"Training on {len(train)} months")
    print(f"Testing on {len(test)} months")
    
    # Build Prophet model
    model = Prophet(yearly_seasonality=True, 
                   weekly_seasonality=False, 
                   daily_seasonality=False)
    model.fit(train)
    
    # Create future dataframe for prediction
    future = model.make_future_dataframe(periods=len(test), freq='MS')
    forecast = model.predict(future)
    
    # Get only test period predictions
    forecast_test = forecast.tail(len(test))
    
    # Calculate MAPE
    mape = abs((test['y'].values - forecast_test['yhat'].values) / test['y'].values).mean() * 100
    print(f"\nProphet MAPE: {mape:.2f}%")
    
    # Plot results
    os.makedirs('charts', exist_ok=True)
    plt.figure(figsize=(12, 5))
    plt.plot(train['ds'], train['y'], label='Training Data', color='steelblue')
    plt.plot(test['ds'], test['y'], label='Actual Sales', color='green')
    plt.plot(forecast_test['ds'], forecast_test['yhat'], label='Prophet Forecast', color='red', linestyle='--')
    plt.fill_between(forecast_test['ds'], 
                     forecast_test['yhat_lower'], 
                     forecast_test['yhat_upper'], 
                     alpha=0.2, color='red', label='Confidence Interval')
    plt.title('Prophet Sales Forecast')
    plt.xlabel('Date')
    plt.ylabel('Sales')
    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('charts/prophet_forecast.png')
    plt.close()
    print("Chart saved: charts/prophet_forecast.png")
    
    return mape

if __name__ == "__main__":
    from load_data import load_data
    from eda import run_eda
    df = load_data()
    monthly_sales = run_eda(df)
    run_prophet(monthly_sales)