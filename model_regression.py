# Linear Regression Modeling for predicting the stock price and testing all the assumptions
# downoad the data from yaho finance 
# feature engineering (to build new feautures)- techinal indicators 
# run linear regession model 
# test for all the assumptions 
# check the prediction/s
import yfinance as yf
import numpy as np
import pandas as pd
import statsmodels.api as sm
import seaborn as sns
import matplotlib.pyplot as plt
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm
from statsmodels.stats.stattools import durbin_watson
from sklearn.metrics import mean_squared_error


def main():
#add stocks wanting to use
    tickers = ['AAPL', 'AMZN','MSFT','QQQ','^GSPC']
    df = yf.download(tickers, start = '2020-01-01', end = '2024-12-31')['Close']
   # print(df)


# feature engineering 
# to predict stock, we have to consider previous day(yesterday) price
    df['AAPL(t-1)']=  df['AAPL'].shift(1)
    df['AMZN(t-1)']=  df['AMZN'].shift(1)
    df['MSFT(t-1)']=  df['MSFT'].shift(1)
    df['QQQ(t-1)']=  df['QQQ'].shift(1)
    df['^GSPC(t-1)']=  df['^GSPC'].shift(1)
#Moving average (MA) - average move/changes --- is a  techinal indicator to understad the short term trend
    df['AAPL_MA_5'] = df['AAPL'].rolling(window = 5).mean() # average of previous 5 values
    df['AMZN_MA_5'] = df['AMZN'].rolling(window = 5).mean()
    df['MSFT_MA_5'] = df['MSFT'].rolling(window = 5).mean()
    df['QQQ_MA_5'] = df['QQQ'].rolling(window = 5).mean()
    df['^GSPC_MA_5'] = df['^GSPC'].rolling(window = 5).mean()
    # set y variable -- aapl stock 
    df['Target'] = df['AAPL'].shift(-1) # target is the following day stock price


    df = df.replace([np.inf, -np.inf], np.nan).dropna()

    # set x and y variable for linear regression model ordinary least square (OLS)
    import statsmodels.api as sm
    X = df[['AAPL(t-1)','^GSPC(t-1)']]
    Y = df['Target']
    X_const = sm.add_constant(X)
    #taron the model
    model = sm.OLS(Y, X_const).fit() # fit the values
    # if p value < .05 - significant 
    #print(model.summary())
    # p value > .05 remove the variable - not significant 
    '''
    coef    std err          t      P>|t|      [0.025      0.975]
------------------------------------------------------------------------------
const          0.5104      1.144      0.446      0.656      -1.735       2.755
AAPL(t-1)      0.4682      0.081      5.764      0.000       0.309       0.628
AMZN(t-1)      0.0645      0.067      0.958      0.338      -0.068       0.197
MSFT(t-1)     -0.0165      0.052     -0.314      0.753      -0.119       0.086
QQQ(t-1)       0.0091      0.102      0.089      0.929      -0.190       0.208
^GSPC(t-1)     0.0053      0.007      0.734      0.463      -0.009       0.019
AAPL_MA_5      0.5158      0.082      6.279      0.000       0.355       0.677
AMZN_MA_5     -0.0593      0.068     -0.866      0.386      -0.194       0.075
MSFT_MA_5      0.0281      0.053      0.531      0.595      -0.076       0.132
QQQ_MA_5      -0.0099      0.104     -0.096      0.924      -0.213       0.194
^GSPC_MA_5    -0.0056      0.007     -0.776      0.438      -0.020       0.009
    
    '''
# dropping all but aapl (t-1), aapl_ma_5,  AND ^GSPC(t-1) for something to corilate to 
    
    X = df[['AAPL(t-1)','^GSPC(t-1)']] # dropped aapl_ma_5 due to VIF
    Y = df['Target']
    X_const = sm.add_constant(X)
    #taron the model
    model = sm.OLS(Y, X_const).fit()
    print(model.summary())
    '''
const         -0.8516      0.729     -1.167      0.243      -2.283       0.579
AAPL(t-1)      0.5689      0.051     11.265      0.000       0.470       0.668
^GSPC(t-1)     0.0008      0.000      2.083      0.037    4.48e-05       0.002
AAPL_MA_5      0.4173      0.050      8.296      0.000       0.319       0.516

all now significant
'''
    df_train_predict = pd.DataFrame()
    df_train_predict['Actual'] = df['Target']
    df_train_predict['Predicted'] =model.predict(X_const)
    # print(df_train_predict)

    '''
             Actual   Predicted
Date                              
2020-01-08   74.779755   72.869442
2020-01-09   74.948799   73.728283
2020-01-10   76.550041   74.889894
2020-01-13   75.516373   75.324727
2020-01-14   75.192749   76.541345
.                ...         ...
2024-12-20  254.367004  249.818541
2024-12-23  257.286682  252.884056
2024-12-24  258.103729  253.752211
2024-12-26  254.685867  256.376592
2024-12-27  251.307877  257.321883
    '''
# plot using matplot
    plt.figure(figsize=(14,6))
    plt.plot(df_train_predict.index, df_train_predict['Actual'], label="Actual", color="black")
    plt.plot(df_train_predict.index, df_train_predict['Predicted'], label="Predicted", color="red")
    plt.title("Actual vs Predicted for AAPL Stock")
    plt.xlabel("Date")
    plt.ylabel("Stock Price")
    plt.legend()
    plt.show()
# Test LR Assumptions
# Check how the model is performing on test data
# using significant values as our x1 , x2 , and x3
    #creating skatter plot for visual
    df = df[['AAPL', 'AAPL(t-1)','^GSPC(t-1)']] #dropeed ma_5
    df = df.dropna()
    sns.pairplot(df)
    plt.show()

    # satisfies one first assumption 
    # #aapl and aapl (t-1) have linear reraltionship, as well as aapl and s&p and aapl_ma_5
# Homoscedasticity fitting residual; wih the predicted value-- we want variance of residual to be constant 
    residual = model.resid # actual - predicted
    fitted = model.fittedvalues # predicted y value
    plt.figure(figsize = (8,5))
    sns.scatterplot(x = fitted, y = residual)
    plt.axhline(0, color = 'red', linestyle = '--')
    plt.title('Test for Homoscedasticity')
    plt.xlabel("Fitted Values")
    plt.ylabel("Residuals")
    plt.show()

# since it was tube like and linearly going side to side we can tell its homoscedastic , if it looks like a funnel its heteroscedastic
# test for multicollinarity - VIF (Variance Inflation Factor) -- for independent variables
    vif = pd.DataFrame()
    vif['Features'] = X_const.columns
    vif["VIF"] = [variance_inflation_factor(X_const.values, i) for i in range(X_const.shape[1])]
    vif = vif[1:]
    print(vif)
    '''
     Features         VIF
1   AAPL(t-1)  419.237402
2  ^GSPC(t-1)    7.635769
3   AAPL_MA_5  413.711674
this tells us that we need to drop AAPL(t-1) or AAPL_MA_5  413.711674 due to high mmulticollinearity
'''

#Normality of residual  visual test (histogram or qq plot)
#checking the histogram to be normally distribution 
    plt.figure(figsize = (6,4))
    plt.hist(residual, bins = 30)
    plt.title("Normality of Residuals")
    plt.show()
# fine but cant 100% tell -qq plot used to test for mormality 
    sm.qqplot(residual, line = '45', fit = True)
    plt.title("QQ Plot")
    plt.show()


#check for auto correlation of residuals : durbin watson test

    dw = durbin_watson(residual)
    #dw is p value, 0.8037 > 0.05 auro correlation not there if p-value less than 0.05 correlaton is seen

    #tested for linearity , homoscedasticity, VIF, Normality of residuals, and auto correlation


    ####### PRIDICT the stock for the year 2025
    tickers = ['AAPL','^GSPC']
    df = yf.download(tickers, start = '2025-01-01', end = '2025-03-31')['Close']
    df['AAPL(t-1)']=  df['AAPL'].shift(1)
    df['^GSPC(t-1)']=  df['^GSPC'].shift(1)
    df = df.dropna()
    #print(df,head)
    X_test = df[['AAPL(t-1)','^GSPC(t-1)']]
    X_test = sm.add_constant(X_test)

    df_results = pd.DataFrame()
    df_results["Actual"] = df['AAPL']
    df_results["Predicted"] = model.predict(X_test)
# plot using matplot between auctual and predicted
    plt.figure(figsize=(14,6))
    plt.plot(df_results.index, df_results['Actual'], label="Actual", color="black")
    plt.plot(df_results.index, df_results['Predicted'], label="Predicted", color="red")
    plt.title("Actual vs Predicted for AAPL Stock(2025)")
    plt.xlabel("Date")
    plt.ylabel("Stock Price")
    plt.tight_layout()
    plt.grid()
    plt.legend()
    plt.show()


    # calculate rmse and mse
    # rmse -> root mean square error sq root(avg((A - P)^2)
    # mse -> mean square error avg((A - P)^2)
    #mse 
    mse = mean_squared_error(df_results['Actual'], df_results["Predicted"])
    rmse = np.sqrt(mse)
    print("rmse and mse: ", rmse, mse)


main()