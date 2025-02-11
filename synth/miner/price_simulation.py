import numpy as np
import requests
from properscoring import crps_ensemble
from scipy import stats
import pandas as pd
from datetime import datetime, timedelta
import os
import json

class HistoricalPriceTracker:
    """
    A class to manage and track historical cryptocurrency prices locally.
    
    Stores prices in a JSON file with timestamp and allows prediction 
    based on accumulated historical data.
    """
    
    def __init__(self, symbol='BTC', data_file='historical_prices.json'):
        """
        Initialize the price tracker.
        
        Args:
            symbol (str): Cryptocurrency symbol
            data_file (str): Path to store historical price data
        """
        self.symbol = symbol
        self.data_file = os.path.join(os.path.dirname(__file__), data_file)
        self.prices = self._load_prices()
        
        # Initial price to use if no historical data
        self.initial_price = 98500
    
    def _load_prices(self):
        """
        Load historical prices from JSON file.
        
        Returns:
            list: List of historical price records
        """
        try:
            if os.path.exists(self.data_file):
                with open(self.data_file, 'r') as f:
                    prices = json.load(f)
                    # Validate loaded prices
                    return [p for p in prices if isinstance(p, dict) and 'price' in p]
            return []
        except Exception as e:
            print(f"Error loading historical prices: {e}")
            return []
    
    def add_price(self, price):
        """
        Add a new price to historical data.
        
        Args:
            price (float): Current price to add
        """
        try:
            # Ensure price is a valid float
            price = float(price)
            
            # Create a price record with current timestamp
            record = {
                'timestamp': datetime.now().isoformat(),
                'price': price
            }
            
            # Add to prices list
            self.prices.append(record)
            
            # Optional: Limit historical data to last 30 days
            cutoff = datetime.now() - timedelta(days=30)
            self.prices = [
                p for p in self.prices 
                if datetime.fromisoformat(p['timestamp']) > cutoff
            ]
            
            # Save to file
            try:
                with open(self.data_file, 'w') as f:
                    json.dump(self.prices, f, indent=2)
            except Exception as e:
                print(f"Error saving historical prices: {e}")
        
        except (ValueError, TypeError) as e:
            print(f"Invalid price provided: {e}")
    
    def predict_24h_price(self, current_price=None):
        """
        Predict price for the next 24 hours based on historical data.
        
        Args:
            current_price (float, optional): Current price to use in prediction
        
        Returns:
            float: Predicted price for the next 24 hours
        """
        # If no prices are available, use the initial or current price
        if not self.prices:
            print("No historical price data available.")
            print(f"Using initial default price: ${self.initial_price:,.2f}")
            return self.initial_price
        
        # Convert prices to a list for easier manipulation
        price_list = [p['price'] for p in self.prices]
        
        # Calculate basic statistics
        current_price = price_list[-1]
        
        # Simple prediction using recent price changes
        if len(price_list) > 1:
            try:
                # Calculate percentage changes
                changes = [
                    (price_list[i] - price_list[i-1]) / price_list[i-1] 
                    for i in range(1, len(price_list))
                ]
                
                # Calculate mean change
                mean_change = sum(changes) / len(changes) if changes else 0
                
                # Predict next 24h price
                predicted_price = current_price * (1 + mean_change)
                
                # Print prediction details
                print("\n--- 24-Hour Price Prediction ---")
                print(f"Current Price: ${current_price:,.2f}")
                print(f"Predicted Price: ${predicted_price:,.2f}")
                print(f"Mean Price Change: {mean_change:.4f}")
                print(f"Historical Data Points: {len(price_list)}")
                
                return predicted_price
            
            except Exception as e:
                print(f"Error in price prediction: {e}")
                return current_price
        
        # If insufficient data, return current price
        print(f"Insufficient historical data. Using current price: ${current_price:,.2f}")
        return current_price

# Create a global instance of the price tracker
price_tracker = HistoricalPriceTracker()

def get_asset_price(asset="BTC"):
    """
    Retrieves the current price of the specified asset.
    Currently, supports BTC via Pyth Network.

    Returns:
        float: Current asset price.
    """
    if asset == "BTC":
        btc_price_id = (
            "e62df6c8b4a85fe1a67db44dc12de5db330f7ac66b72dc658afedf0f4a415b43"
        )
        endpoint = f"https://hermes.pyth.network/api/latest_price_feeds?ids[]={btc_price_id}"  # TODO: this endpoint is deprecated
        try:
            response = requests.get(endpoint)
            response.raise_for_status()
            data = response.json()
            if not data or len(data) == 0:
                raise ValueError("No price data received")
            price_feed = data[0]
            price = float(price_feed["price"]["price"]) / (10**8)
            return price
        except Exception as e:
            print(f"Error fetching {asset} price: {str(e)}")
            return None
    else:
        # For other assets, implement accordingly
        print(f"Asset '{asset}' not supported.")
        return None

def calculate_moving_averages(price_path, short_window=12, long_window=36):
    """
    Calculate short and long-term moving averages.
    Args:
        price_path: Array of prices
        short_window: Window for short-term MA (default: 1 hour = 12 * 5min)
        long_window: Window for long-term MA (default: 3 hours = 36 * 5min)
    Returns:
        tuple: (short_ma, long_ma)
    """
    short_ma = np.convolve(price_path, np.ones(short_window)/short_window, mode='valid')
    long_ma = np.convolve(price_path, np.ones(long_window)/long_window, mode='valid')
    return short_ma, long_ma

def calculate_confidence_intervals(price_paths, confidence=0.95):
    """
    Calculate confidence intervals for price paths.
    Args:
        price_paths: Array of price paths
        confidence: Confidence level (default: 0.95 for 95% CI)
    Returns:
        tuple: (mean_path, lower_bound, upper_bound)
    """
    mean_path = np.mean(price_paths, axis=0)
    std_path = np.std(price_paths, axis=0)
    z_score = stats.norm.ppf((1 + confidence) / 2)
    margin = z_score * std_path
    return mean_path, mean_path - margin, mean_path + margin

def calculate_price_statistics(price_paths):
    """
    Calculate various statistics for price paths.
    Args:
        price_paths: Array of price paths
    Returns:
        dict: Dictionary containing various statistics
    """
    final_prices = price_paths[:, -1]
    return {
        'mean': np.mean(final_prices),
        'std': np.std(final_prices),
        'min': np.min(final_prices),
        'max': np.max(final_prices),
        'percentile_25': np.percentile(final_prices, 25),
        'median': np.median(final_prices),
        'percentile_75': np.percentile(final_prices, 75),
        'skewness': stats.skew(final_prices),
        'kurtosis': stats.kurtosis(final_prices)
    }

def minimize_square_deviation(simulated_prices, target_prices, current_price, learning_rate=0.01, max_iterations=1000):
    """
    Minimize square deviation between simulated prices and target prices using gradient descent.

    Args:
        simulated_prices (numpy.ndarray): Initial array of simulated price paths.
        target_prices (numpy.ndarray): Target or reference price paths.
        learning_rate (float, optional): Step size for gradient descent. Defaults to 0.01.
        max_iterations (int, optional): Maximum number of optimization iterations. Defaults to 1000.

    Returns:
        numpy.ndarray: Optimized price path with minimized square deviation.
    """
    # Create a copy of the simulated prices to avoid modifying the original
    optimized_prices = simulated_prices.copy()
    
    for _ in range(max_iterations):
        # Calculate current square deviation
        current_deviation = optimized_prices - target_prices
        
        # Compute gradient (derivative of square deviation)
        gradient = 2 * current_deviation
        
        # Update prices using gradient descent
        optimized_prices -= learning_rate * gradient
        
        optimized_prices = np.clip(optimized_prices, current_price * 0.93, current_price * 1.02)
        # Optional: Add a stopping criterion based on deviation magnitude
        total_deviation = np.sum(np.square(current_deviation))
        if total_deviation < 1e-6:  # Convergence threshold
            break
    
    return optimized_prices

def simulate_single_price_path(
    current_price, time_increment, time_length, sigma
):
    """
    Simulate a single crypto asset price path.
    
    Ensures the final price is between current_price*0.9 and current_price*1.2.
    
    Args:
        current_price (float): Starting price of the asset
        time_increment (float): Time between price steps
        time_length (float): Total simulation time
        sigma (float): Volatility parameter
    
    Returns:
        np.ndarray: Simulated price path constrained within specified range
    """
    one_hour = 3600
    dt = time_increment / one_hour
    num_steps = int(time_length / time_increment)
    std_dev = sigma * np.sqrt(dt)
    price_change_pcts = np.random.normal(0, std_dev, size=num_steps)
    
    # delta = sigma * 5
    # for i in range(len(price_change_pcts)):
    #     if np.random.rand() < 0.001:
    #         x = np.random.uniform(-1, 1)
    #         x = np.sign(x) * np.sqrt(np.abs(x))
    #         price_change_pcts[i] = delta * np.sign(x) * x ** 2

    # p = current_price

    THRESHOLD = 0.0181 * current_price
    for i in range(len(price_change_pcts)):
        curp = p * (1 + price_change_pcts[i])
        if curp > current_price + THRESHOLD or curp < current_price - THRESHOLD:
            if np.random.rand() < 0.15 * np.abs(curp - current_price) / THRESHOLD:
                if np.abs(curp - current_price) > np.abs(p * (1 - price_change_pcts[i]) - current_price):
                    price_change_pcts[i] = -price_change_pcts[i]
        p *= 1 + price_change_pcts[i]

    cumulative_returns = np.cumprod(1 + price_change_pcts)
    cumulative_returns = np.insert(cumulative_returns, 0, 1.0)
    generated_price_path = current_price * cumulative_returns
    
    price_path = minimize_square_deviation(generated_price_path, generated_price_path, current_price)

    return price_path

def simulate_crypto_price_paths(
    current_price, time_increment, time_length, num_simulations, sigma
):
    """
    Simulate multiple crypto asset price paths with statistical analysis.
    Returns:
        tuple: (price_paths, statistics, confidence_intervals, moving_averages)
    """
    price_paths = []
    final_prices = []
    # Target midpoint with very strong mean reversion
    # target_midpoint = price_tracker.predict_24h_price(current_price)
    
    for sim_num in range(num_simulations):
        price_path = simulate_single_price_path(
            current_price, time_increment, time_length, sigma
        )
        price_paths.append(price_path)
        final_prices.append(price_path[-1])
        
        # Log final price for each simulation
        print(f"Simulation {sim_num + 1} - Final Price: ${price_path[-1]:,.2f}")
    
    price_paths = np.array(price_paths)
    final_prices = np.array(final_prices)
    
    # Calculate statistics and analysis
    stats_dict = calculate_price_statistics(price_paths)
    
    # Add final price statistics to the existing stats dictionary
    stats_dict['final_prices'] = {
        'mean': np.mean(final_prices),
        'median': np.median(final_prices),
        'std': np.std(final_prices),
        'min': np.min(final_prices),
        'max': np.max(final_prices)
    }
    
    mean_path, lower_ci, upper_ci = calculate_confidence_intervals(price_paths)
    
    # Calculate moving averages for the mean path
    short_ma, long_ma = calculate_moving_averages(mean_path)
    
    return {
        'price_paths': price_paths,
        'statistics': stats_dict,
        'confidence_intervals': {
            'mean': mean_path,
            'lower': lower_ci,
            'upper': upper_ci
        },
        'moving_averages': {
            'short_term': short_ma,
            'long_term': long_ma
        }
    }

def analyze_confidence_intervals(price_paths, confidence_levels=[0.99, 0.95, 0.90, 0.80]):
    """
    Analyze confidence intervals at multiple confidence levels.
    
    Args:
        price_paths (np.ndarray): Simulated price paths
        confidence_levels (list): List of confidence levels to analyze
    
    Returns:
        dict: Detailed confidence interval analysis
    """
    mean_path = np.mean(price_paths, axis=0)
    std_path = np.std(price_paths, axis=0)
    
    ci_analysis = {}
    for level in confidence_levels:
        z_score = stats.norm.ppf((1 + level) / 2)
        upper = mean_path + z_score * std_path
        lower = mean_path - z_score * std_path
        
        # Calculate width statistics
        widths = upper - lower
        
        # Calculate relative width (as percentage of mean price)
        relative_widths = widths / mean_path * 100
        
        ci_analysis[level] = {
            'mean_width': np.mean(widths),
            'max_width': np.max(widths),
            'min_width': np.min(widths),
            'width_std': np.std(widths),
            'mean_relative_width': np.mean(relative_widths),
            'max_relative_width': np.max(relative_widths),
            'min_relative_width': np.min(relative_widths),
            'upper_bound': upper,
            'lower_bound': lower
        }
    
    return ci_analysis

def evaluate_simulation(price_paths, actual_prices=None, confidence_level=0.95):
    """
    Evaluate the quality of price path simulations using various metrics.
    """
    n_sims, n_steps = price_paths.shape
    
    # Previous statistical properties calculation...
    final_prices = price_paths[:, -1]
    mean_path = np.mean(price_paths, axis=0)
    std_path = np.std(price_paths, axis=0)
    
    # Enhanced confidence interval analysis
    ci_detailed = analyze_confidence_intervals(price_paths)
    
    # Calculate time-based violation statistics
    violations = {}
    for level, ci_data in ci_detailed.items():
        upper = ci_data['upper_bound']
        lower = ci_data['lower_bound']
        
        # Count paths outside the bounds at each time step
        above_upper = np.sum(price_paths > upper.reshape(1, -1), axis=0)
        below_lower = np.sum(price_paths < lower.reshape(1, -1), axis=0)
        
        expected_violations = n_sims * (1 - level)
        violations[level] = {
            'mean_upper_violations': np.mean(above_upper),
            'mean_lower_violations': np.mean(below_lower),
            'max_upper_violations': np.max(above_upper),
            'max_lower_violations': np.max(below_lower),
            'expected_violations': expected_violations,
            'violation_ratio': (np.mean(above_upper) + np.mean(below_lower)) / expected_violations
        }
    
    # Previous evaluation metrics...
    final_price_stats = {
        'mean': np.mean(final_prices),
        'median': np.median(final_prices),
        'std': np.std(final_prices),
        'skewness': stats.skew(final_prices),
        'kurtosis': stats.kurtosis(final_prices),
        'normality_test': stats.normaltest(final_prices)
    }
    
    path_properties = {
        'mean_volatility': np.mean(np.std(np.diff(price_paths, axis=1) / price_paths[:, :-1], axis=1)),
        'max_drawdown': np.mean([np.max((np.maximum.accumulate(path) - path) / np.maximum.accumulate(path)) 
                                for path in price_paths]),
        'path_diversity': np.mean(np.std(price_paths, axis=0) / mean_path)
    }
    
    eval_results = {
        'distribution_stats': final_price_stats,
        'path_properties': path_properties,
        'confidence_intervals': ci_detailed,
        'violations': violations
    }
    
    # Add volatility comparison
    try:
        historical_data = get_historical_data()
        if historical_data is not None:
            volatility_comparison = compare_volatility(price_paths, historical_data['price'])
            eval_results['volatility_comparison'] = volatility_comparison
    except Exception as e:
        print(f"Warning: Could not perform volatility comparison: {e}")
    
    return eval_results

def print_evaluation_report(eval_results):
    """
    Print a formatted report of the evaluation metrics with enhanced CI analysis.
    """
    print("\n=== Simulation Evaluation Report ===\n")
    
    print("1. Final Price Distribution Statistics:")
    print(f"   Mean: ${eval_results['distribution_stats']['mean']:,.2f}")
    print(f"   Median: ${eval_results['distribution_stats']['median']:,.2f}")
    print(f"   Standard Deviation: ${eval_results['distribution_stats']['std']:,.2f}")
    print(f"   Skewness: {eval_results['distribution_stats']['skewness']:.3f}")
    print(f"   Kurtosis: {eval_results['distribution_stats']['kurtosis']:.3f}")
    
    print("\n2. Path Properties:")
    print(f"   Mean Volatility: {eval_results['path_properties']['mean_volatility']:.3f}")
    print(f"   Average Max Drawdown: {eval_results['path_properties']['max_drawdown']:.3f}")
    print(f"   Path Diversity: {eval_results['path_properties']['path_diversity']:.3f}")
    
    print("\n3. Detailed Confidence Interval Analysis:")
    for level, ci_data in eval_results['confidence_intervals'].items():
        print(f"\n   {level*100}% Confidence Interval:")
        print(f"      Mean Width: ${ci_data['mean_width']:,.2f}")
        print(f"      Relative Width: {ci_data['mean_relative_width']:.1f}% of price")
        print(f"      Width Range: ${ci_data['min_width']:,.2f} to ${ci_data['max_width']:,.2f}")
        
        violations = eval_results['violations'][level]
        print(f"      Violations Analysis:")
        print(f"         Upper Violations: {violations['mean_upper_violations']:.1f} paths (max: {violations['max_upper_violations']})")
        print(f"         Lower Violations: {violations['mean_lower_violations']:.1f} paths (max: {violations['max_lower_violations']})")
        print(f"         Expected Violations: {violations['expected_violations']:.1f} paths")
        print(f"         Violation Ratio: {violations['violation_ratio']:.2f} (1.0 is ideal)")
    
    # Add volatility comparison section if available
    if 'volatility_comparison' in eval_results:
        print("\n4. Volatility Comparison (Annualized):")
        vc = eval_results['volatility_comparison']
        
        print("\n   Simulated Volatility:")
        print(f"      Mean: {vc['simulated']['mean_volatility']:.3f}")
        print(f"      Std Dev: {vc['simulated']['volatility_std']:.3f}")
        print(f"      Range: {vc['simulated']['min_volatility']:.3f} to {vc['simulated']['max_volatility']:.3f}")
        
        if 'historical' in vc:
            print("\n   Historical Volatility:")
            print(f"      Mean: {vc['historical']['mean_volatility']:.3f}")
            print(f"      Std Dev: {vc['historical']['volatility_std']:.3f}")
            print(f"      Range: {vc['historical']['min_volatility']:.3f} to {vc['historical']['max_volatility']:.3f}")
            
            print("\n   Comparison Ratios (1.0 is ideal):")
            print(f"      Volatility Ratio: {vc['analysis']['volatility_ratio']:.2f}")
            print(f"      Std Dev Ratio: {vc['analysis']['std_ratio']:.2f}")
            print(f"      Range Ratio: {vc['analysis']['range_ratio']:.2f}")

def get_historical_data(symbol='BTC', days=30):
    """
    Fetch historical price data from CoinGecko API.
    
    Args:
        symbol (str): Cryptocurrency symbol (default: 'BTC')
        days (int): Number of days of historical data (2-90 days)
    
    Returns:
        pd.DataFrame: Historical price data with timestamps and prices
    """
    try:
        # Ensure days is within the allowed range
        days = max(2, min(days, 90))
        
        url = f"https://api.coingecko.com/api/v3/coins/bitcoin/market_chart"
        params = {
            'vs_currency': 'usd',
            'days': days
        }
        response = requests.get(url, params=params)
        
        # Check response status
        if response.status_code != 200:
            print(f"API Error: Received status code {response.status_code}")
            print(f"Response content: {response.text}")
            return None
        
        # Parse JSON response
        data = response.json()
        
        # Detailed error checking
        if not data:
            print("Error: Empty response received from API")
            return None
        
        if 'prices' not in data:
            print("Error: 'prices' key not found in API response")
            print("Full API response:", data)
            return None
        
        # Convert to DataFrame
        df = pd.DataFrame(data['prices'], columns=['timestamp', 'price'])
        
        # Validate DataFrame
        if df.empty:
            print("Error: No price data retrieved")
            return None
        
        # Convert timestamp
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        
        # Additional logging
        print(f"Successfully retrieved {len(df)} historical price data points")
        print(f"Price range: ${df['price'].min():,.2f} - ${df['price'].max():,.2f}")
        
        return df
    
    except requests.RequestException as req_err:
        print(f"Network error fetching historical data: {req_err}")
        return None
    except ValueError as val_err:
        print(f"Value error processing historical data: {val_err}")
        return None
    except Exception as e:
        print(f"Unexpected error fetching historical data: {e}")
        return None

def calculate_historical_volatility(prices, window='24H'):
    """
    Calculate historical volatility from price data.
    
    Args:
        prices (pd.Series): Historical price data
        window (str): Rolling window size for volatility calculation
    
    Returns:
        dict: Historical volatility metrics
    """
    # Calculate returns
    returns = np.log(prices / prices.shift(1)).dropna()
    
    # Calculate rolling volatility
    rolling_vol = returns.rolling(window=window).std() * np.sqrt(365 * 24)  # Annualized
    
    return {
        'mean_volatility': rolling_vol.mean(),
        'max_volatility': rolling_vol.max(),
        'min_volatility': rolling_vol.min(),
        'current_volatility': rolling_vol.iloc[-1],
        'volatility_std': rolling_vol.std(),
        'rolling_volatility': rolling_vol
    }

def compare_volatility(simulated_paths, historical_prices=None):
    """
    Compare simulated volatility with historical volatility.
    
    Args:
        simulated_paths (np.ndarray): Simulated price paths
        historical_prices (pd.Series, optional): Historical price data
    
    Returns:
        dict: Volatility comparison metrics
    """
    # Calculate simulated volatility
    sim_returns = np.diff(np.log(simulated_paths), axis=1)
    sim_vol = np.std(sim_returns, axis=1) * np.sqrt(365 * 24)  # Annualized
    
    sim_metrics = {
        'mean_volatility': np.mean(sim_vol),
        'volatility_std': np.std(sim_vol),
        'max_volatility': np.max(sim_vol),
        'min_volatility': np.min(sim_vol)
    }
    
    comparison = {'simulated': sim_metrics}
    
    # If historical data is provided, compare with it
    if historical_prices is not None:
        hist_vol = calculate_historical_volatility(historical_prices)
        comparison['historical'] = hist_vol
        
        # Calculate comparison metrics
        comparison['analysis'] = {
            'volatility_ratio': sim_metrics['mean_volatility'] / hist_vol['mean_volatility'],
            'std_ratio': sim_metrics['volatility_std'] / hist_vol['volatility_std'],
            'range_ratio': (sim_metrics['max_volatility'] - sim_metrics['min_volatility']) / 
                          (hist_vol['max_volatility'] - hist_vol['min_volatility'])
        }
    
    return comparison

def predict_24h_price(current_price=None):
    """
    Predict the price for the next 24 hours based on local historical data.
    
    Args:
        current_price (float, optional): Current price to add to historical data
    
    Returns:
        float: Predicted price for the next 24 hours
    """
    # If no current price is provided, use the initial price
    if current_price is None:
        current_price = price_tracker.initial_price
    
    # Ensure current_price is a valid float
    try:
        current_price = float(current_price)
    except (ValueError, TypeError):
        print(f"Invalid price provided. Using initial price: {price_tracker.initial_price}")
        current_price = price_tracker.initial_price
    
    # Always add the price to historical tracking
    price_tracker.add_price(current_price)
    
    # Predict price using local historical data
    try:
        predicted_price = price_tracker.predict_24h_price()
        return predicted_price
    except Exception as e:
        print(f"Error in price prediction: {e}")
        return price_tracker.initial_price
    except Exception as e:
        print(f"Error in price prediction: {e}")
        return price_tracker.initial_price