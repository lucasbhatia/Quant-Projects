
# try and write
# optimize the code
# # import all needed packages
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px 
import yfinance as yf

def main():
# 3 stocks JPM- JP Morgan, MS - Morgan Stanley, BAC- Bank of America
# download stock data from Yahoo Finance
    stock_rec = ['JPM', 'MS', 'BAC']
    start_date = '2024-01-01'
    end_date = '2025-01-01'
    data = yf.download(stock_rec, start = start_date, end = end_date)['Close']
    print(data)

# chart the stocks

    chart_JPM = px.line(data, x = data.index, y = data['JPM'], title = 'Closing Price of JPM', color_discrete_sequence = ['red'])
# chart_JPM.show()

    chart_MS = px.line(data, x = data.index, y = data['MS'], title = 'Closing Price of MS', color_discrete_sequence = ['green'])
# chart_MS.show()


    chart_BAC = px.line(data, x = data.index, y = data['BAC'], title = 'Closing Price of BAC', color_discrete_sequence = ['blue'])
# chart_BAC.show()

# chart all the stocks
    stocks_chart = px.line(data, title = 'Closing Prices of JPM, BAC, & MS')
    stocks_chart.show()

# calculating simple returns [St -(St -1))] /(st-1)
    simple_returns = data.pct_change()
    simple_returns = simple_returns.dropna() #drop nan values
    # print(simple_returns)

# calculating log return => ln (St/(st-1)) 
    log_returns = np.log(data/data.shift(1))
    log_returns = log_returns.dropna()
    # print(log_returns)
# portfolio returns = rp = w1r1 + w2r2 + w3r3 =>[w1,w2,w3].[r1,r2,r3]
    #how much of portfolio is assest to each stock within 
    weights = np.array([1/3,1/3,1/3]) # equally distrubuted
    portfolio_simple_returns = simple_returns.dot(weights)
    # print(portfolio_simple_returns)

    #Portfolio returns of log returns
    portfolio_log_returns = log_returns.dot(weights)
    # print(portfolio_log_returns)

# annaulized return using simple (1+ avg return)^252 - 1
    annualized_simple_returns = (1 + portfolio_simple_returns.mean()) ** 252 - 1
    print(annualized_simple_returns)

# annaulized return log return -> return *252
    annualized_log_returns = portfolio_log_returns.mean() * 252
    print(annualized_log_returns)


# finding volatility 
    daily_volatility = np.std(portfolio_simple_returns)
    annual_volatility = daily_volatility * np.sqrt(252)
    print(daily_volatility, annual_volatility)

# alpha (SPY - S&P 500)
    benchmark = yf.download('^GSPC', start = start_date, end = end_date)['Close']
    benchmark = benchmark.pct_change() #simple return for s&p
    benchmark = benchmark.dropna()
    # print(benchmark)

   

# calculating beta -- beta = covariance(Rp,Rm)/Var(Rm)
# covariance:  - how 2 variable (portfoilio, market) are moving together 


    portfolio_returns = portfolio_simple_returns.to_numpy().flatten()
    benchmark_returns = benchmark.to_numpy().flatten()
    # covariance matrix on portfolio returns and benchmark return
    cov_matrix = np.cov(portfolio_returns, benchmark_returns)
    print('covariance matrix is', cov_matrix)
    #print(benchmark)
    beta = cov_matrix[0,1]/cov_matrix[1,1]
    print('beta is ', beta)
    # beta = 0.xx => is less than 1 means our portfolio is less volitile than the market
    # for every 1 % chang in the market, out portfolio tend to change by ~ beta value in the same direction 
#calculating alpha risk-free rate(Rf)
# using risk free rate = .07
    risk_free_rate = .07
    alpha = (np.mean(portfolio_simple_returns) - risk_free_rate/252) - beta * (np.mean(benchmark)- risk_free_rate/252)
    alpha = alpha * 252
    print ("alpha is ", alpha)
    # alpha represents excess return of a portfolio relative to its benchmark 
    # example aplha = .1445 our portfolio outperformed the benchmark by 14.45 %


#  Sortino Ration - std of neagtive returns
    negative_returns = portfolio_simple_returns[portfolio_simple_returns < 0]
    downside_dev = np.std(negative_returns) # daily downside standard deviation 
    # annualize it 

    # = (Rp - Rf)/sigma(d)
    sortino_ratio = (annualized_simple_returns - risk_free_rate)/downside_dev
    downside_dev = downside_dev * np.sqrt(252) # annualized downside std deviation
    print("Downside standard deviation", downside_dev)
    print("sortino ratio is", sortino_ratio) # for every unit of downside risk the portfolio is returning (sortino) of excess return 
    # sortino raion of 2.5< is very good
# Sharpe Ration - (Rp - Rf)/sigma(total volitlity)
    sharpe_ratio = (annualized_simple_returns - risk_free_rate)/ annual_volatility
    print("sharpe Ratio is ", sharpe_ratio) # risk adjusted return- for every 1 unit of risk , the portfolio is returning (sharpe) return 
    # ratio > 1 is considered to be good
# Calmer ratio Rp/Max Drawdown
# Max Drawdown -> Cumlative Return

    cumulative_simple_returns = (1 + portfolio_simple_returns).cumprod() # cumulative simple returns
    # Maxdrawdown

    maxdrawdown = ((cumulative_simple_returns.cummax() - cumulative_simple_returns)/ cumulative_simple_returns.cummax()).max()
    print("cumlative simple returns\n", cumulative_simple_returns)
    print("max drawdown is ", maxdrawdown) # worst hostorical loss from peak to bottom
# calmer ratio solving

    calmer_ratio = annualized_simple_returns / maxdrawdown
    print("Calmer ratio is ", calmer_ratio)
# Treynor ratio (Rp-Rf)/beta
    treynor_ratio = (annualized_simple_returns - risk_free_rate) / beta

# Value at Risk (VaR) (Historoical Method) -- potential loss in portfolio

    # *******  example portfolio value ******************
    portfolio_value = 1000000
    # loss at 90 percentile
    var_90 = np.percentile(portfolio_simple_returns, 10) * portfolio_value
    # loss at 95 percentile
    var_95 = np.percentile(portfolio_simple_returns, 5) * portfolio_value
    # loss at 99 percentile
    var_99 = np.percentile(portfolio_simple_returns, 1) * portfolio_value
    # higher percentile higher loss 
    #print (what var you want to see)

# Conditional VaR / Expected Shortfall => e[loss/loss > VaR]
    c_var = portfolio_simple_returns[portfolio_simple_returns <= np.percentile(portfolio_simple_returns,5 )].mean()
    c_var = c_var * portfolio_value # worst loss your portfolio ca take
    # print (cvar)

main()

