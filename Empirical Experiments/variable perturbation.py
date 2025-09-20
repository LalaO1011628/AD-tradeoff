import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split
from openpyxl import Workbook
from openpyxl.utils.dataframe import dataframe_to_rows
from itertools import combinations

# read data(Concrete8 as an example)
df = pd.read_excel(r"C:\Users\001\Desktop\adaboost-master\adaboost-master\data\UCI\Concrete8.xls")

X = df.drop(columns=['y']).to_numpy()
y = df['y'].to_numpy()

# define the number of features in the dataset
min_variables = 1
max_variables = 8 # 8 as an example

results_train = pd.DataFrame()
results_test = pd.DataFrame()

# generate submodesl by randomly selecting feature groups
for r in range(min_variables, max_variables+1):  # choose feature from 1 to maximum sequentially
    for subset in combinations(range(8), r):
        X_subset = X[:, subset]

        X_train, X_test, y_train, y_test = train_test_split(X_subset, y, test_size = 0.2, shuffle=False)

        model = LinearRegression()
        model.fit(X_train, y_train)
        
        ytrain_pred = model.predict(X_train)
        y_pred = model.predict(X_test)
        mse_train = mean_squared_error(ytrain_pred, y_train)
        mse_test = mean_squared_error(y_test, y_pred)
        print(mse_train,mse_test)
        
        col_name = "_".join(map(str, subset))
        results_train[col_name] = ytrain_pred
        results_test[col_name] = y_pred