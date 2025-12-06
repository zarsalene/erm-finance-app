"""
Realistic Historical Financial Data Generator
For Empirical Risk Model Demo
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

# Set random seed for reproducibility
np.random.seed(42)
random.seed(42)

def generate_realistic_stock_data(
    start_date='2022-01-01',
    end_date='2024-12-31',
    initial_price=100,
    ticker='STOCK',
    volatility=0.02,
    drift=0.0005,
    include_crashes=True
):
    """
    Generate realistic stock price data using Geometric Brownian Motion
    with market crashes and volatility clustering
    
    Parameters:
    - start_date: Start date for historical data
    - end_date: End date for historical data
    - initial_price: Starting stock price
    - ticker: Stock ticker symbol
    - volatility: Daily volatility (standard deviation)
    - drift: Expected daily return (mu)
    - include_crashes: Add realistic market crashes
    """
    
    # Generate date range
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    n_days = len(dates)
    
    # Initialize arrays
    prices = np.zeros(n_days)
    prices[0] = initial_price
    
    # Geometric Brownian Motion with enhancements
    for i in range(1, n_days):
        # Base volatility with clustering effect
        if i > 20:
            # Volatility clustering: high volatility follows high volatility
            recent_returns = np.diff(prices[max(0, i-20):i]) / prices[max(0, i-20):i-1]
            recent_vol = np.std(recent_returns) if len(recent_returns) > 0 else volatility
            current_vol = 0.7 * volatility + 0.3 * recent_vol
        else:
            current_vol = volatility
        
        # Random walk component
        daily_return = drift + current_vol * np.random.randn()
        
        # Add market regime changes
        if random.random() < 0.01:  # 1% chance of regime change
            daily_return += np.random.choice([-0.03, 0.03])  # Sudden shift
        
        # Calculate new price
        prices[i] = prices[i-1] * (1 + daily_return)
    
    # Add realistic market crashes
    if include_crashes:
        # Add 1-2 market crashes
        n_crashes = random.randint(1, 2)
        for _ in range(n_crashes):
            crash_start = random.randint(100, n_days - 50)
            crash_magnitude = random.uniform(-0.15, -0.25)  # 15-25% crash
            crash_duration = random.randint(5, 15)  # 5-15 days
            
            # Gradual crash
            for j in range(crash_duration):
                if crash_start + j < n_days:
                    daily_crash = crash_magnitude / crash_duration
                    prices[crash_start + j] *= (1 + daily_crash)
            
            # Partial recovery
            recovery_duration = random.randint(20, 40)
            recovery_amount = abs(crash_magnitude) * 0.6  # Recover 60%
            for j in range(recovery_duration):
                if crash_start + crash_duration + j < n_days:
                    daily_recovery = recovery_amount / recovery_duration
                    prices[crash_start + crash_duration + j] *= (1 + daily_recovery)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Date': dates,
        'Ticker': ticker,
        'Open': prices * (1 + np.random.uniform(-0.005, 0.005, n_days)),
        'High': prices * (1 + np.random.uniform(0, 0.015, n_days)),
        'Low': prices * (1 - np.random.uniform(0, 0.015, n_days)),
        'Close': prices,
        'Volume': np.random.randint(1000000, 10000000, n_days)
    })
    
    # Calculate returns
    df['Daily_Return'] = df['Close'].pct_change()
    df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))
    
    return df


def generate_portfolio_data(start_date='2022-01-01', end_date='2024-12-31'):
    """
    Generate realistic multi-asset portfolio data
    """
    
    # Generate different asset types
    assets = {
        'Tech_Stock': {
            'volatility': 0.025,
            'drift': 0.0008,
            'initial': 150
        },
        'Blue_Chip': {
            'volatility': 0.015,
            'drift': 0.0005,
            'initial': 200
        },
        'Bond_ETF': {
            'volatility': 0.005,
            'drift': 0.0002,
            'initial': 50
        },
        'Commodity': {
            'volatility': 0.03,
            'drift': 0.0003,
            'initial': 80
        },
        'Crypto': {
            'volatility': 0.05,
            'drift': 0.001,
            'initial': 30000
        }
    }
    
    portfolio_data = {}
    
    for ticker, params in assets.items():
        df = generate_realistic_stock_data(
            start_date=start_date,
            end_date=end_date,
            initial_price=params['initial'],
            ticker=ticker,
            volatility=params['volatility'],
            drift=params['drift']
        )
        portfolio_data[ticker] = df
    
    return portfolio_data


def generate_portfolio_returns(start_date='2022-01-01', end_date='2024-12-31', 
                               portfolio_value=10000, weights=None):
    """
    Generate realistic portfolio returns based on asset allocation
    
    Parameters:
    - weights: Dictionary of asset weights (must sum to 1)
    """
    
    if weights is None:
        # Default balanced portfolio
        weights = {
            'Tech_Stock': 0.25,
            'Blue_Chip': 0.30,
            'Bond_ETF': 0.25,
            'Commodity': 0.15,
            'Crypto': 0.05
        }
    
    # Generate individual asset data
    portfolio_data = generate_portfolio_data(start_date, end_date)
    
    # Combine returns based on weights
    dates = portfolio_data['Tech_Stock']['Date']
    combined_returns = np.zeros(len(dates))
    
    for ticker, weight in weights.items():
        if ticker in portfolio_data:
            returns = portfolio_data[ticker]['Daily_Return'].fillna(0).values
            combined_returns += weight * returns
    
    # Calculate portfolio value over time
    portfolio_values = np.zeros(len(dates))
    portfolio_values[0] = portfolio_value
    
    for i in range(1, len(dates)):
        portfolio_values[i] = portfolio_values[i-1] * (1 + combined_returns[i])
    
    # Create final DataFrame
    portfolio_df = pd.DataFrame({
        'Date': dates,
        'Portfolio_Value': portfolio_values,
        'Daily_Return': combined_returns,
        'Daily_PnL': portfolio_values * combined_returns,
        'Cumulative_Return': (portfolio_values / portfolio_value - 1) * 100
    })
    
    return portfolio_df, portfolio_data


def add_realistic_features(df):
    """
    Add realistic financial metrics and indicators
    """
    # Rolling volatility (30-day)
    df['Volatility_30d'] = df['Daily_Return'].rolling(window=30).std() * np.sqrt(252) * 100
    
    # Drawdown
    df['Cumulative_Max'] = df['Portfolio_Value'].cummax()
    df['Drawdown'] = (df['Portfolio_Value'] - df['Cumulative_Max']) / df['Cumulative_Max'] * 100
    
    # Moving averages
    df['MA_50'] = df['Portfolio_Value'].rolling(window=50).mean()
    df['MA_200'] = df['Portfolio_Value'].rolling(window=200).mean()
    
    # Sharpe ratio (rolling 60-day)
    df['Sharpe_60d'] = (
        df['Daily_Return'].rolling(window=60).mean() / 
        df['Daily_Return'].rolling(window=60).std() * np.sqrt(252)
    )
    
    return df


# ===== MAIN EXECUTION =====

if __name__ == "__main__":
    print("🔄 Generating Realistic Historical Financial Data...")
    print("=" * 60)
    
    # 1. Generate individual stock data
    print("\n📈 Generating Tech Stock Data...")
    tech_stock = generate_realistic_stock_data(
        start_date='2022-01-01',
        end_date='2024-12-31',
        initial_price=150,
        ticker='TECH',
        volatility=0.025,
        drift=0.0008,
        include_crashes=True
    )
    
    # 2. Generate portfolio data
    print("📊 Generating Multi-Asset Portfolio Data...")
    portfolio_df, individual_assets = generate_portfolio_returns(
        start_date='2022-01-01',
        end_date='2024-12-31',
        portfolio_value=10000
    )
    
    # 3. Add realistic features
    print("🔧 Adding Financial Metrics...")
    portfolio_df = add_realistic_features(portfolio_df)
    
    # 4. Save to CSV files
    print("\n💾 Saving Data to CSV Files...")
    
    # Save individual stock
    tech_stock.to_csv('tech_stock_historical.csv', index=False)
    print(f"   ✅ Saved: tech_stock_historical.csv ({len(tech_stock)} rows)")
    
    # Save portfolio data
    portfolio_df.to_csv('portfolio_historical.csv', index=False)
    print(f"   ✅ Saved: portfolio_historical.csv ({len(portfolio_df)} rows)")
    
    # Save individual assets
    for ticker, data in individual_assets.items():
        filename = f'{ticker.lower()}_historical.csv'
        data.to_csv(filename, index=False)
        print(f"   ✅ Saved: {filename}")
    
    # 5. Display summary statistics
    print("\n" + "=" * 60)
    print("📊 DATASET SUMMARY STATISTICS")
    print("=" * 60)
    
    print(f"\n📅 Date Range: {portfolio_df['Date'].min()} to {portfolio_df['Date'].max()}")
    print(f"📆 Total Days: {len(portfolio_df)}")
    
    print(f"\n💰 Portfolio Performance:")
    print(f"   Initial Value: ${portfolio_df['Portfolio_Value'].iloc[0]:,.2f}")
    print(f"   Final Value: ${portfolio_df['Portfolio_Value'].iloc[-1]:,.2f}")
    print(f"   Total Return: {portfolio_df['Cumulative_Return'].iloc[-1]:.2f}%")
    print(f"   Max Drawdown: {portfolio_df['Drawdown'].min():.2f}%")
    
    print(f"\n📉 Risk Metrics:")
    print(f"   Average Daily Return: {portfolio_df['Daily_Return'].mean()*100:.4f}%")
    print(f"   Daily Volatility: {portfolio_df['Daily_Return'].std()*100:.4f}%")
    print(f"   Annual Volatility: {portfolio_df['Daily_Return'].std()*np.sqrt(252)*100:.2f}%")
    print(f"   Sharpe Ratio: {(portfolio_df['Daily_Return'].mean()/portfolio_df['Daily_Return'].std()*np.sqrt(252)):.2f}")
    
    print(f"\n🎲 Distribution Stats:")
    print(f"   Best Day: +{portfolio_df['Daily_Return'].max()*100:.2f}%")
    print(f"   Worst Day: {portfolio_df['Daily_Return'].min()*100:.2f}%")
    print(f"   Skewness: {portfolio_df['Daily_Return'].skew():.2f}")
    print(f"   Kurtosis: {portfolio_df['Daily_Return'].kurtosis():.2f}")
    
    print("\n" + "=" * 60)
    print("✅ Data Generation Complete!")
    print("=" * 60)
    
    # Display first few rows
    print("\n📋 Sample Data (First 5 rows):")
    print(portfolio_df[['Date', 'Portfolio_Value', 'Daily_Return', 'Cumulative_Return']].head())
    
    print("\n🎯 Files ready for your empirical risk model!")