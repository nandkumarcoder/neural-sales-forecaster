import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_sales_data(days=1095): # 3 years
    np.random.seed(42)
    start_date = datetime(2023, 1, 1)
    
    dates = [start_date + timedelta(days=i) for i in range(days)]
    
    # Base sales
    base_sales = 500
    
    # 1. Trend: Long term growth
    trend = np.linspace(0, 300, days)
    
    # 2. Weekly Seasonality: Peak sales on Friday, Saturday, Sunday
    weekly = np.array([100 if d.weekday() in [4, 5, 6] else 0 for d in dates])
    
    # 3. Yearly Seasonality: Peak in Summer (May/June) and Winter (November/December)
    yearly = 150 * np.sin(2 * np.pi * np.array([d.timetuple().tm_yday for d in dates]) / 365)
    
    # 4. Holiday Spikes: Christmas (Dec 20-24) and Black Friday (late Nov)
    holidays = np.zeros(days)
    for i, d in enumerate(dates):
        # Christmas
        if d.month == 12 and 20 <= d.day <= 24:
            holidays[i] = 400 + np.random.normal(50, 10)
        # Black Friday (approx Nov 24-27)
        if d.month == 11 and 23 <= d.day <= 26:
            holidays[i] = 500 + np.random.normal(50, 10)
            
    # 5. Random Noise
    noise = np.random.normal(0, 30, days)
    
    # Combine components
    sales = base_sales + trend + weekly + yearly + holidays + noise
    sales = np.clip(sales, 50, None) # Ensure no negative sales
    
    df = pd.DataFrame({
        'Date': dates,
        'Sales': np.round(sales, 2)
    })
    
    df.to_csv('sales_data.csv', index=False)
    print(f"Dataset generated and saved to sales_data.csv. Rows: {len(df)}")

if __name__ == '__main__':
    generate_sales_data()
