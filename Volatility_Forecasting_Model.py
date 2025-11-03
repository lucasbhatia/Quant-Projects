# pulls stock price data directly from Yahoo Finance
import yfinance as yf
# organizing data into tables
import pandas as pd
# math operations
import numpy as np


# ----------------------- gathering the data -----------------------------

        # grabs data for SPY between january 1st 2015 and Sep 30th 2025
        # output full table with columns like Open, High, Low, Close, Volume
data = yf.download("SPY", start="2015-01-01", end="2025-09-30") #using lower dataset
#data = yf.download("SPY", start="2020-01-01", end="2020-03-01")

        #we only keep the closing price each day
prices = data['Close']
        # prices.shift(1) means: take yesterday’s price, prices / prices.shift(1) = today ÷ yesterday, take the natural log it makes the math nicer
returns = np.log(prices / prices.shift(1))
        # siz of movemnet "was it stormy"
squared_returns = returns ** 2


if data.empty:
    print("Download failed or rate limited.")
else:
    df = pd.DataFrame(index=data.index)
    df["Price"] = prices
    df["Return"] = returns
    df["SquaredReturn"] = squared_returns
        
        # Drop the first row which has NaN return values
    df = df.dropna()
    print(df.head(10))

# -----------------Naive baseline: forecast tomorrow using yesterday's storm size --------

df["Naive_Forecast"] = df["SquaredReturn"].shift(1)
#sanity check: forecast at t equals squared return at t-1


        # Example: pick a date and compare
        #some_idx = df.index.get_loc(df.index[10])  #-- just an example row
naive_eval = df[["Naive_Forecast", "SquaredReturn"]].dropna()
    #print(naive_eval.head(5))


# -------- Rolling variance baseline (60-day window) average of the last 60 days of squared returns--------

df["Rolling60_Forecast"] = df["SquaredReturn"].rolling(window=60).mean()

        #add to data
rolling_eval = df[["Rolling60_Forecast", "SquaredReturn"]].dropna()
    #print(rolling_eval(5))
    #^ first 5 rows 


# --------EWMA (λ = 0.94) rolling average that “forgets” old info slowly------------

        # forecast for the next day = lambda * forecast(day) + ( lamda-1 ) * r(day)^2
        #If λ is close to 1 → long memory, reacts slowly.
        #If λ is smaller → short memory, reacts quickly.
lambda_val = 0.94
            #pandas built-in exponentially weighted mean
df["EWMA_Forecast"] = df["SquaredReturn"].ewm(alpha=(1-lambda_val)).mean()
ewma_eval = df[["EWMA_Forecast", "SquaredReturn"]].dropna()

    # print(ewma_eval.head(5))  # preview first 5 rows
#----------- comparing ------

baseline_eval = df[["Naive_Forecast", "Rolling60_Forecast", "EWMA_Forecast", "SquaredReturn"]].dropna()
print(baseline_eval.head(10))  # preview first 10 rows

# --- MSE ---
# Make a clean evaluation DataFrame

mse = {}
for col in ["Naive_Forecast", "Rolling60_Forecast", "EWMA_Forecast"]:
    mse[col] = np.mean((baseline_eval[col] - baseline_eval["SquaredReturn"])**2)

# --- QLIKE ---
# adding small number so when doing the math--- Forecast = 0 or SquaredReturn = 0
eps = 1e-8
qlike = {}
for col in ["Naive_Forecast", "Rolling60_Forecast", "EWMA_Forecast"]:
    qlike[col] = np.mean(
        (baseline_eval["SquaredReturn"] + eps) / (baseline_eval[col] + eps)
        - np.log((baseline_eval["SquaredReturn"] + eps) / (baseline_eval[col] + eps))
        - 1
    )
# --- Print results ---
print("MSE Results:")
for k,v in mse.items():
    print(f"{k}: {v:.8f}")

print("\nQLIKE Results:")
for k,v in qlike.items():
    print(f"{k}: {v:.8f}")


# ==================== GARCH(1,1) Model ====================

from arch import arch_model
# We will forecast 1-day ahead volatility

# Use returns, not squared returns, because arch model handles it internally
# (it models the variance of the returns directly)
train = df["Return"].dropna()

# Define the model:
# p=1, q=1 means GARCH(1,1)
# dist="normal" = assume normal distribution for shocks
garch11 = arch_model(train, vol="GARCH", p=1, q=1, dist="normal")

# Fit the model
garch11_fit = garch11.fit(disp="off")   # disp="off" hides optimization output
print(garch11_fit.summary())

# ==================== Forecasting ====================


# 1. Define the model
# p=1, q=1 → GARCH(1,1)
# vol="GARCH" → we’re fitting a GARCH volatility model
# dist="normal" → assume returns are normally distributed
garch11 = arch_model(train, vol="GARCH", p=1, q=1, dist="normal")

# 2. Fit the model
# disp="off" → hides optimization output clutter
garch11_fit = garch11.fit(disp="off")
print(garch11_fit.summary())   # shows ω, α, β estimates

# 3. Forecast volatility (variance)
# horizon=1 → 1-step-ahead forecast (tomorrow’s variance)
# reindex=True → aligns forecasts with your df index (dates)
garch_forecast = garch11_fit.forecast(horizon=1, reindex=True)

# 4. Save forecasted variance into your main dataframe
# "h.1" column = variance forecast 1 day ahead
df["GARCH11_Normal"] = garch_forecast.variance["h.1"]

# 5. Inspect first 10 rows of squared returns vs. GARCH forecasts
print(df[["SquaredReturn", "GARCH11_Normal"]].dropna().head(10))


# ================== Evaluation ==================

# Drop missing rows (due to shifts or rolling windows)
eval_df = df.dropna(subset=["SquaredReturn", "Naive_Forecast", 
                            "Rolling60_Forecast", "EWMA_Forecast", 
                            "GARCH11_Normal"])

# --------- 1. Mean Squared Error (MSE) ---------
mse = {}
for col in ["Naive_Forecast", "Rolling60_Forecast", "EWMA_Forecast", "GARCH11_Normal"]:
    mse[col] = np.mean((eval_df[col] - eval_df["SquaredReturn"])**2)

print("\n===== MSE Results =====")
for k, v in mse.items():
    print(f"{k}: {v:.10f}")

# --------- 2. QLIKE Loss ---------
# QLIKE penalizes bad volatility forecasts more harshly
qlike = {}
for col in ["Naive_Forecast", "Rolling60_Forecast", "EWMA_Forecast", "GARCH11_Normal"]:
    qlike[col] = np.mean(np.log(eval_df[col]) + eval_df["SquaredReturn"] / eval_df[col])

print("\n===== QLIKE Results =====")
for k, v in qlike.items():
    print(f"{k}: {v:.10f}")

    import matplotlib.pyplot as plt

#------------- Plot realized volatility (squared returns) vs forecasts---------------
plt.figure(figsize=(14,6))

plt.plot(df.index, df["SquaredReturn"], label="Realized Volatility", color="black", alpha=0.7)
plt.plot(df.index, df["Naive_Forecast"], label="Naive Forecast", alpha=0.7)
plt.plot(df.index, df["Rolling60_Forecast"], label="Rolling 60-Day Forecast", alpha=0.7)
plt.plot(df.index, df["EWMA_Forecast"], label="EWMA Forecast", alpha=0.7)
plt.plot(df.index, df["GARCH11_Normal"], label="GARCH(1,1) Forecast", alpha=0.9)

plt.title("Volatility Forecasts vs Realized Volatility", fontsize=14)
plt.xlabel("Date")
plt.ylabel("Volatility (squared returns)")
plt.legend()
plt.show()

# ================== Volatility Strategies ==================

# Use GARCH forecast as volatility predictor
df["Forecast_Vol"] = df["GARCH11_Normal"]

# ===========================================================
# 1. Volatility-Timing Strategy (simple threshold rule)
# ===========================================================
threshold = df["Forecast_Vol"].median()

# If forecast vol is high → 50% exposure
# If forecast vol is low  → 100% exposure
df["Position_Timing"] = np.where(df["Forecast_Vol"] > threshold, 0.5, 1.0)

# Strategy returns (log returns * position)
df["Strategy_Timing"] = df["Return"] * df["Position_Timing"]

# ===========================================================
# 2. Volatility-Targeting Strategy (risk parity style)
# ===========================================================
target_vol = 0.10  # target 10% annualized volatility

# Convert forecast variance → daily vol → annualized vol
forecast_vol_annual = np.sqrt(df["Forecast_Vol"]) * np.sqrt(252)

# Position size = target vol / forecast vol
df["Position_Target"] = target_vol / forecast_vol_annual

# Limit position size (max 2x leverage)
df["Position_Target"] = df["Position_Target"].clip(0, 2)

# Strategy returns
df["Strategy_Target"] = df["Return"] * df["Position_Target"]

# ===========================================================
# 3. Buy & Hold Benchmark
# ===========================================================
df["SPY_Returns"] = df["Return"]  # already daily log returns


# ===========================================================
# Strategy Performance Function (keep name consistent!)
# ===========================================================
def strategy_performance(returns, name="Strategy"):
    """Calculate performance metrics for a return series."""
    daily_returns = np.exp(returns) - 1  # convert log → % returns

    # Final wealth (start = 1)
    final_wealth = (1 + daily_returns).prod()

    # Annualized return
    ann_return = (1 + daily_returns.mean())**252 - 1  

    # Annualized volatility
    ann_vol = daily_returns.std() * np.sqrt(252)

    # Sharpe ratio (risk-free ~0%)
    sharpe = ann_return / ann_vol if ann_vol > 0 else np.nan

    # Max drawdown
    cumulative = (1 + daily_returns).cumprod()
    running_max = cumulative.cummax()
    drawdown = (cumulative - running_max) / running_max
    max_dd = drawdown.min()

    return {
        "Name": name,
        "Final Wealth": round(final_wealth, 4),
        "Ann Return": round(ann_return, 4),
        "Ann Vol": round(ann_vol, 4),
        "Sharpe": round(sharpe, 4),
        "Max Drawdown": round(max_dd, 4)
    }

# ===========================================================
# Apply strategies
# ===========================================================
results = []

# 1. Buy & Hold
results.append(strategy_performance(df["Return"], name="Buy & Hold"))

# 2. Naive Timing
df["Position_Naive"] = np.where(df["Naive_Forecast"] > df["Naive_Forecast"].median(), 0.5, 1.0)
results.append(strategy_performance(df["Return"] * df["Position_Naive"], name="Naive Timing"))

# 3. Rolling60 Timing
df["Position_Rolling"] = np.where(df["Rolling60_Forecast"] > df["Rolling60_Forecast"].median(), 0.5, 1.0)
results.append(strategy_performance(df["Return"] * df["Position_Rolling"], name="Rolling60 Timing"))

# 4. EWMA Timing
df["Position_EWMA"] = np.where(df["EWMA_Forecast"] > df["EWMA_Forecast"].median(), 0.5, 1.0)
results.append(strategy_performance(df["Return"] * df["Position_EWMA"], name="EWMA Timing"))

# 5. GARCH(1,1) Timing
df["Position_GARCH"] = np.where(df["GARCH11_Normal"] > df["GARCH11_Normal"].median(), 0.5, 1.0)
results.append(strategy_performance(df["Return"] * df["Position_GARCH"], name="GARCH(1,1) Timing"))

# ===========================================================
# Print Clean Comparison Table
# ===========================================================
perf_df = pd.DataFrame(results).set_index("Name")
print("\n===== STRATEGY PERFORMANCE COMPARISON =====")
print(perf_df)
