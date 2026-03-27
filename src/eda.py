import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os

def run_eda(df):
    # Convert Order Date to datetime
    df['Order Date'] = pd.to_datetime(df['Order Date'])
    
    # Sort by date
    df = df.sort_values('Order Date')
    
    # Group sales by month
    df['Month'] = df['Order Date'].dt.to_period('M')
    monthly_sales = df.groupby('Month')['Sales'].sum().reset_index()
    monthly_sales['Month'] = monthly_sales['Month'].dt.to_timestamp()
    
    print("Monthly Sales Summary:")
    print(monthly_sales.head(10))
    
    # Create charts folder if not exists
    os.makedirs('charts', exist_ok=True)
    
    # Plot 1 - Monthly Sales Over Time
    plt.figure(figsize=(12, 5))
    plt.plot(monthly_sales['Month'], monthly_sales['Sales'], marker='o', color='steelblue')
    plt.title('Monthly Sales Over Time')
    plt.xlabel('Date')
    plt.ylabel('Sales')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('charts/monthly_sales.png')
    plt.close()
    print("\nChart saved: charts/monthly_sales.png")
    
    # Plot 2 - Sales by Category
    category_sales = df.groupby('Category')['Sales'].sum()
    plt.figure(figsize=(8, 5))
    category_sales.plot(kind='bar', color=['steelblue', 'coral', 'green'])
    plt.title('Total Sales by Category')
    plt.xlabel('Category')
    plt.ylabel('Sales')
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig('charts/sales_by_category.png')
    plt.close()
    print("Chart saved: charts/sales_by_category.png")
    
    return monthly_sales

if __name__ == "__main__":
    from load_data import load_data
    df = load_data()
    monthly_sales = run_eda(df)