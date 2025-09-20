import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.datasets import make_regression
from sklearn.metrics import mean_squared_error, mean_absolute_error

np.random.seed(1234)
tf.random.set_seed(1234)

# read data(Concrete8 as an example)
df = pd.read_excel(r"C:\Users\001\Desktop\adaboost-master\adaboost-master\data\UCI\Concrete8.xls")

X = df.drop(columns=['y']).to_numpy()
y = df['y'].to_numpy()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, shuffle=False)

# define base model (BPNN)
def create_base_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(64, activation='relu', input_shape=(X_train.shape[1],)),
        tf.keras.layers.Dense(512, activation='relu'),
        tf.keras.layers.Dense(1, activation='linear')
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

base_model = create_base_model()
base_model.fit(X_train, y_train, epochs=50, verbose=0)

# define function of perturbing 'weights' parameter
def perturb_model_weights(original_model, noise_scale=0.01):
    perturbed_model = create_base_model()
    perturbed_weights = original_model.get_weights()
    for i in range(len(perturbed_weights)):
        noise = np.random.normal(0, noise_scale, size=perturbed_weights[i].shape)
        perturbed_weights[i] += noise
    perturbed_model.set_weights(perturbed_weights)
    return perturbed_model

# calculate MAPE
def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100

all_train_predictions = []; all_test_predictions = []
metrics = {'RMSE': [], 'MAE': [], 'MAPE': []}

# generate 100 homogeneous submodesl and evaluate
for i in range(100):
    model = perturb_model_weights(base_model)
    train_preds = model.predict(X_train).flatten()
    preds = model.predict(X_test).flatten()
    all_train_predictions.append(train_preds)
    all_test_predictions.append(preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    mape = mean_absolute_percentage_error(y_test, preds)
    metrics['RMSE'].append(rmse)
    metrics['MAE'].append(mae)
    metrics['MAPE'].append(mape)

print(metrics)
