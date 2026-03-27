import pandas as pd

def load_data():
    # Load the Excel file
    data_path = '/home/vboxuser/sales-forecasting/data/superstore.xlsx'
    
    # Read the file
    df = pd.read_excel(data_path)
    
    # Show basic info
    print("Dataset loaded successfully")
    print(f"Shape: {df.shape}")
    print(f"\nColumns: {list(df.columns)}")
    print(f"\nFirst 5 rows:")
    print(df.head())
    
    return df

if __name__ == "__main__":
    df = load_data()