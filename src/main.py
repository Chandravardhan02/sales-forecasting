import mlflow
from load_data import load_data
from eda import run_eda
from arima_model import run_arima
from prophet_model import run_prophet

mlflow.set_experiment("sales_forecasting")

with mlflow.start_run():
    df = load_data()
    monthly_sales = run_eda(df)
    
    arima_mape = run_arima(monthly_sales)
    prophet_mape = run_prophet(monthly_sales)
    
    mlflow.log_metric("arima_mape", arima_mape)
    mlflow.log_metric("prophet_mape", prophet_mape)
    
    print(f"\n--- Final Results ---")
    print(f"ARIMA MAPE:   {arima_mape:.2f}%")
    print(f"Prophet MAPE: {prophet_mape:.2f}%")
    
    if prophet_mape < arima_mape:
        print("Winner: Prophet")
        mlflow.log_param("best_model", "Prophet")
    else:
        print("Winner: ARIMA")
        mlflow.log_param("best_model", "ARIMA")