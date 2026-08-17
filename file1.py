# ============================================================
# AAPL STOCK PRICE FORECASTING
# ARIMA + XGBOOST + LSTM
# ============================================================

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from math import sqrt

# ------------------------------------------------------------
# Statistical / ML libraries
# ------------------------------------------------------------

from statsmodels.tsa.arima.model import ARIMA

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import MinMaxScaler

from xgboost import XGBRegressor

# ------------------------------------------------------------
# Deep Learning
# ------------------------------------------------------------

import tensorflow as tf

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

np.random.seed(42)
tf.random.set_seed(42)


# ============================================================
# 2. LOAD DATA
# ============================================================

csv_path = "/Users/snehagandhi/AAPL-Stock-Price-Forecasting/data/AAPL_historical.csv"

df = pd.read_csv(
    csv_path,
    index_col=0,
    parse_dates=True
)

# Sort chronologically
df = df.sort_index()

# Make sure index is datetime
df.index = pd.to_datetime(
    df.index,
    errors="coerce"
)

# Convert Close to numeric
df["Close"] = pd.to_numeric(
    df["Close"],
    errors="coerce"
)

# Remove missing Close values
df = df.dropna(
    subset=["Close"]
)

# Remove duplicate dates
df = df[
    ~df.index.duplicated(
        keep="first"
    )
]

# Closing price series
close = df["Close"].copy()
print(df.shape)

# ============================================================
# 3. BASIC INFORMATION
# ============================================================

print("=" * 80)
print("AAPL STOCK PRICE FORECASTING")
print("ARIMA + XGBOOST + LSTM")
print("=" * 80)

print(f"\nTotal observations: {len(close)}")

print(
    f"Date range: "
    f"{close.index.min().date()} → "
    f"{close.index.max().date()}"
)

print(
    f"Minimum price: ${close.min():.2f}"
)

print(
    f"Maximum price: ${close.max():.2f}"
)


# ============================================================
# 4. TRAIN / TEST SPLIT
# ============================================================

split_idx = int(
    len(close) * 0.80
)

train = close.iloc[
    :split_idx
].copy()

test = close.iloc[
    split_idx:
].copy()

print("\n" + "=" * 80)
print("TRAIN / TEST SPLIT")
print("=" * 80)

print(
    f"Training observations: {len(train)}"
)

print(
    f"Testing observations:  {len(test)}"
)

print("\nTraining period:")

print(
    f"{train.index[0].date()} → "
    f"{train.index[-1].date()}"
)

print("\nTesting period:")

print(
    f"{test.index[0].date()} → "
    f"{test.index[-1].date()}"
)


# ============================================================
# 5. EVALUATION FUNCTION
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    mae = mean_absolute_error(
        actual,
        predicted
    )

    mse = mean_squared_error(
        actual,
        predicted
    )

    rmse = np.sqrt(mse)

    # Safe MAPE calculation
    denominator = np.where(
        actual == 0,
        1e-8,
        actual
    )

    mape = np.mean(
        np.abs(
            (actual - predicted)
            / denominator
        )
    ) * 100

    return mae, mse, rmse, mape


# ============================================================
# ============================================================
# PART A — ARIMA
# ============================================================
# ============================================================

print("\n")
print("=" * 80)
print("PART A — ARIMA")
print("=" * 80)


# ============================================================
# 6. ARIMA GRID SEARCH
# ============================================================

best_aic = np.inf
best_order = None

p_values = range(0, 6)
d_values = range(0, 3)
q_values = range(0, 6)

print("\nSearching ARIMA orders...")

for p in p_values:

    for d in d_values:

        for q in q_values:

            try:

                model = ARIMA(
                    train,
                    order=(p, d, q)
                )

                result = model.fit()

                if result.aic < best_aic:

                    best_aic = result.aic

                    best_order = (
                        p,
                        d,
                        q
                    )

            except Exception:

                continue


if best_order is None:

    raise ValueError(
        "ARIMA grid search failed. "
        "No valid ARIMA model was found."
    )


print(
    f"\nBest ARIMA order: {best_order}"
)

print(
    f"Best AIC: {best_aic:.2f}"
)


# ============================================================
# 7. FIT BEST ARIMA
# ============================================================

arima_model = ARIMA(
    train,
    order=best_order
)

arima_fit = arima_model.fit()


# ============================================================
# 8. ARIMA TEST FORECAST
# ============================================================

arima_forecast_obj = arima_fit.get_forecast(
    steps=len(test)
)

arima_pred = (
    arima_forecast_obj
    .predicted_mean
)

arima_pred.index = test.index


# ============================================================
# 9. ARIMA METRICS
# ============================================================

arima_mae, arima_mse, arima_rmse, arima_mape = calculate_metrics(
    test.values,
    arima_pred.values
)

print("\nARIMA Test Performance")

print(
    f"MAE:  {arima_mae:.4f}"
)

print(
    f"MSE:  {arima_mse:.4f}"
)

print(
    f"RMSE: {arima_rmse:.4f}"
)

print(
    f"MAPE: {arima_mape:.2f}%"
)


# ============================================================
# 10. ARIMA PLOT
# ============================================================

plt.figure(
    figsize=(14, 7)
)

plt.plot(
    train.index,
    train.values,
    label="Training"
)

plt.plot(
    test.index,
    test.values,
    label="Actual Test"
)

plt.plot(
    arima_pred.index,
    arima_pred.values,
    label="ARIMA Prediction",
    linestyle="--"
)

plt.title(
    f"AAPL — ARIMA{best_order}: Actual vs Predicted"
)

plt.xlabel("Date")
plt.ylabel("Price (USD)")

plt.legend()
plt.grid(True)

plt.show()


# ============================================================
# ============================================================
# PART B — XGBOOST
# ============================================================
# ============================================================

print("\n")
print("=" * 80)
print("PART B — XGBOOST")
print("=" * 80)


# ============================================================
# 11. PREPARE DATA FOR XGBOOST
# ============================================================

xgb_df = df.copy()

# Make sure Close is numeric
xgb_df["Close"] = pd.to_numeric(
    xgb_df["Close"],
    errors="coerce"
)


# ------------------------------------------------------------
# Make Volume numeric if it exists
# ------------------------------------------------------------

if "Volume" in xgb_df.columns:

    xgb_df["Volume"] = (
        xgb_df["Volume"]
        .astype(str)
        .str.replace(
            ",",
            "",
            regex=False
        )
    )

    xgb_df["Volume"] = pd.to_numeric(
        xgb_df["Volume"],
        errors="coerce"
    )


# ============================================================
# 12. CREATE LAG FEATURES
# ============================================================

lag_values = [
    1,
    2,
    3,
    5,
    10,
    20
]

for lag in lag_values:

    xgb_df[
        f"Close_Lag_{lag}"
    ] = (
        xgb_df["Close"]
        .shift(lag)
    )


# ============================================================
# 13. RETURN FEATURES
# ============================================================

# IMPORTANT:
# Shift by 1 so that the return features only use
# information available BEFORE the prediction day.
#
# This prevents look-ahead leakage.

xgb_df["Return_1D"] = (
    xgb_df["Close"]
    .pct_change(1)
    .shift(1)
)

xgb_df["Return_5D"] = (
    xgb_df["Close"]
    .pct_change(5)
    .shift(1)
)

xgb_df["Return_20D"] = (
    xgb_df["Close"]
    .pct_change(20)
    .shift(1)
)


# ============================================================
# 14. ROLLING FEATURES
# ============================================================

# shift(1) ensures current-day Close is not used.

xgb_df["Rolling_Mean_5"] = (
    xgb_df["Close"]
    .shift(1)
    .rolling(5)
    .mean()
)

xgb_df["Rolling_Mean_10"] = (
    xgb_df["Close"]
    .shift(1)
    .rolling(10)
    .mean()
)

xgb_df["Rolling_Mean_20"] = (
    xgb_df["Close"]
    .shift(1)
    .rolling(20)
    .mean()
)

xgb_df["Rolling_Std_5"] = (
    xgb_df["Close"]
    .shift(1)
    .rolling(5)
    .std()
)

xgb_df["Rolling_Std_10"] = (
    xgb_df["Close"]
    .shift(1)
    .rolling(10)
    .std()
)

xgb_df["Rolling_Std_20"] = (
    xgb_df["Close"]
    .shift(1)
    .rolling(20)
    .std()
)


# ============================================================
# 15. MOMENTUM FEATURES
# ============================================================

xgb_df["Momentum_5"] = (
    xgb_df["Close"].shift(1)
    -
    xgb_df["Close"].shift(6)
)

xgb_df["Momentum_20"] = (
    xgb_df["Close"].shift(1)
    -
    xgb_df["Close"].shift(21)
)


# ============================================================
# 16. VOLUME FEATURES
# ============================================================

if "Volume" in xgb_df.columns:

    xgb_df["Volume_Lag_1"] = (
        xgb_df["Volume"]
        .shift(1)
    )

    xgb_df["Volume_MA_5"] = (
        xgb_df["Volume"]
        .shift(1)
        .rolling(5)
        .mean()
    )

    xgb_df["Volume_MA_20"] = (
        xgb_df["Volume"]
        .shift(1)
        .rolling(20)
        .mean()
    )


# ============================================================
# 17. DEFINE FEATURE COLUMNS
# ============================================================

feature_columns = [

    "Close_Lag_1",
    "Close_Lag_2",
    "Close_Lag_3",
    "Close_Lag_5",
    "Close_Lag_10",
    "Close_Lag_20",

    "Return_1D",
    "Return_5D",
    "Return_20D",

    "Rolling_Mean_5",
    "Rolling_Mean_10",
    "Rolling_Mean_20",

    "Rolling_Std_5",
    "Rolling_Std_10",
    "Rolling_Std_20",

    "Momentum_5",
    "Momentum_20"
]


if "Volume" in xgb_df.columns:

    feature_columns.extend([
        "Volume_Lag_1",
        "Volume_MA_5",
        "Volume_MA_20"
    ])


# ============================================================
# 18. REMOVE MISSING VALUES
# ============================================================

xgb_df = xgb_df.dropna(
    subset=feature_columns + ["Close"]
).copy()


# ============================================================
# 19. FORCE ALL FEATURES TO NUMERIC
# ============================================================

for column in feature_columns:

    xgb_df[column] = pd.to_numeric(
        xgb_df[column],
        errors="coerce"
    )

xgb_df["Close"] = pd.to_numeric(
    xgb_df["Close"],
    errors="coerce"
)

xgb_df = xgb_df.dropna(
    subset=feature_columns + ["Close"]
).copy()


# ============================================================
# 20. CREATE X AND Y
# ============================================================

X = xgb_df[
    feature_columns
].copy()

y = xgb_df[
    "Close"
].copy()


# ============================================================
# 21. FORCE NUMPY FLOAT64
# ============================================================

X = X.astype(
    np.float64
)

y = y.astype(
    np.float64
)


# ============================================================
# 22. CHECK DATA TYPES
# ============================================================

print("\nXGBoost feature data types:")

print(
    X.dtypes
)

print(
    "\nAny object/string columns?"
)

print(
    X.select_dtypes(
        include=["object"]
    ).columns.tolist()
)


# ============================================================
# 23. TRAIN / TEST SPLIT
# ============================================================

split_date = close.index[
    split_idx
]

xgb_train_mask = (
    xgb_df.index < split_date
)

xgb_test_mask = (
    xgb_df.index >= split_date
)

X_train_xgb = X.loc[
    xgb_train_mask
]

y_train_xgb = y.loc[
    xgb_train_mask
]

X_test_xgb = X.loc[
    xgb_test_mask
]

y_test_xgb = y.loc[
    xgb_test_mask
]


print("\n")
print("=" * 80)
print("XGBOOST FEATURE MATRIX")
print("=" * 80)

print(
    f"Training samples: "
    f"{len(X_train_xgb)}"
)

print(
    f"Testing samples: "
    f"{len(X_test_xgb)}"
)

print(
    f"Number of features: "
    f"{len(feature_columns)}"
)


# ============================================================
# 24. XGBOOST BASE MODEL
# ============================================================

xgb_base = XGBRegressor(

    objective="reg:squarederror",

    n_estimators=500,

    learning_rate=0.03,

    max_depth=5,

    subsample=0.8,

    colsample_bytree=0.8,

    reg_alpha=0.0,

    reg_lambda=1.0,

    random_state=42,

    n_jobs=-1
)


# ============================================================
# 25. TIME-SERIES CROSS VALIDATION
# ============================================================

tscv = TimeSeriesSplit(
    n_splits=3
)


# ============================================================
# 26. XGBOOST PARAMETER GRID
# ============================================================

param_grid = {

    "max_depth": [
        3,
        5
    ],

    "learning_rate": [
        0.03,
        0.05
    ],

    "n_estimators": [
        300,
        500
    ],

    "subsample": [
        0.8
    ],

    "colsample_bytree": [
        0.8
    ]
}


# ============================================================
# 27. GRID SEARCH
# ============================================================

print(
    "\nRunning XGBoost Time-Series Grid Search..."
)

xgb_grid = GridSearchCV(

    estimator=xgb_base,

    param_grid=param_grid,

    scoring="neg_root_mean_squared_error",

    cv=tscv,

    n_jobs=-1,

    verbose=1,

    error_score="raise"
)

xgb_grid.fit(
    X_train_xgb,
    y_train_xgb
)


# ============================================================
# 28. BEST PARAMETERS
# ============================================================

print("\n")
print("=" * 80)
print("BEST XGBOOST MODEL")
print("=" * 80)

print(
    "Best parameters:"
)

print(
    xgb_grid.best_params_
)

print(
    f"\nBest CV RMSE: "
    f"{-xgb_grid.best_score_:.4f}"
)


# ============================================================
# 29. FINAL XGBOOST MODEL
# ============================================================

xgb_model = (
    xgb_grid.best_estimator_
)


# ============================================================
# 30. TEST PREDICTIONS
# ============================================================

xgb_pred = xgb_model.predict(
    X_test_xgb
)


# ============================================================
# 31. XGBOOST METRICS
# ============================================================

xgb_mae, xgb_mse, xgb_rmse, xgb_mape = calculate_metrics(

    y_test_xgb.values,

    xgb_pred
)


print("\n")
print("=" * 80)
print("XGBOOST TEST PERFORMANCE")
print("=" * 80)

print(
    f"MAE:  {xgb_mae:.4f}"
)

print(
    f"MSE:  {xgb_mse:.4f}"
)

print(
    f"RMSE: {xgb_rmse:.4f}"
)

print(
    f"MAPE: {xgb_mape:.2f}%"
)


# ============================================================
# 32. FEATURE IMPORTANCE
# ============================================================

importance = pd.Series(

    xgb_model.feature_importances_,

    index=feature_columns

)

importance = importance.sort_values(
    ascending=False
)


print("\n")
print("=" * 80)
print("TOP XGBOOST FEATURES")
print("=" * 80)

print(
    importance.head(15)
)


# ============================================================
# 33. FEATURE IMPORTANCE PLOT
# ============================================================

plt.figure(
    figsize=(10, 7)
)

importance.head(
    15
).sort_values().plot(
    kind="barh"
)

plt.title(
    "XGBoost — Top Feature Importances"
)

plt.xlabel(
    "Importance"
)

plt.ylabel(
    "Feature"
)

plt.grid(True)

plt.show()


# ============================================================
# 34. ACTUAL VS XGBOOST PREDICTION
# ============================================================

plt.figure(
    figsize=(14, 7)
)

plt.plot(
    y_test_xgb.index,
    y_test_xgb.values,
    label="Actual Test"
)

plt.plot(
    y_test_xgb.index,
    xgb_pred,
    label="XGBoost Predicted",
    linestyle="--"
)

plt.title(
    "AAPL — XGBoost: Actual vs Predicted"
)

plt.xlabel("Date")
plt.ylabel("Price (USD)")

plt.legend()

plt.grid(True)

plt.show()


# ============================================================
# ============================================================
# PART C — LSTM
# ============================================================
# ============================================================

print("\n")
print("=" * 80)
print("PART C — LSTM")
print("=" * 80)


# ============================================================
# 35. PREPARE LSTM DATA
# ============================================================

# FIX:
# The original code used close_lstm before defining it.
#
# We explicitly define it from the cleaned Close series.

close_lstm = close.copy()

close_lstm = close_lstm.sort_index()

print("\n")
print("=" * 70)
print("LSTM LOOKBACK-WINDOW SELECTION")
print("=" * 70)

print(
    f"Total observations: "
    f"{len(close_lstm)}"
)

print(
    f"Start date: "
    f"{close_lstm.index.min()}"
)

print(
    f"End date:   "
    f"{close_lstm.index.max()}"
)


# ============================================================
# 36. LSTM TRAIN / TEST SPLIT
# ============================================================

split_idx_lstm = int(
    len(close_lstm) * 0.80
)

train_lstm = (
    close_lstm.iloc[
        :split_idx_lstm
    ]
    .copy()
)

test_lstm = (
    close_lstm.iloc[
        split_idx_lstm:
    ]
    .copy()
)

print(
    "\nTraining observations:",
    len(train_lstm)
)

print(
    "Testing observations:",
    len(test_lstm)
)


# ============================================================
# 37. SCALE DATA
# ============================================================

# IMPORTANT:
# Fit scaler ONLY on training data.
# This avoids data leakage.

scaler_lstm = MinMaxScaler(
    feature_range=(0, 1)
)

train_scaled = (
    scaler_lstm
    .fit_transform(
        train_lstm.values.reshape(-1, 1)
    )
)

test_scaled = (
    scaler_lstm
    .transform(
        test_lstm.values.reshape(-1, 1)
    )
)


# ============================================================
# 38. FUNCTION TO CREATE SEQUENCES
# ============================================================

def create_sequences(
    data,
    window
):

    X = []
    y = []

    for i in range(
        window,
        len(data)
    ):

        X.append(
            data[
                i - window:i,
                0
            ]
        )

        y.append(
            data[
                i,
                0
            ]
        )

    X = np.array(X)
    y = np.array(y)

    X = X.reshape(
        X.shape[0],
        X.shape[1],
        1
    )

    return X, y


# ============================================================
# 39. LOOKBACK WINDOWS TO TEST
# ============================================================

# YES — KEEP 60 DAYS.
#
# The model will compare:
# 30 days
# 60 days
# 90 days
# 120 days
#
# and automatically select the best one.

lookback_windows = [
    30,
    60,
    90,
    120
]

print(
    "\nLookback windows being tested:"
)

print(
    lookback_windows
)


# ============================================================
# 40. FUNCTION TO BUILD LSTM MODEL
# ============================================================

def build_lstm_model(window):

    model = Sequential()

    model.add(
        LSTM(
            64,
            return_sequences=True,
            input_shape=(window, 1)
        )
    )

    model.add(
        Dropout(0.2)
    )

    model.add(
        LSTM(64)
    )

    model.add(
        Dropout(0.2)
    )

    model.add(
        Dense(1)
    )

    model.compile(
        optimizer="adam",
        loss="mse"
    )

    return model


# ============================================================
# 41. VALIDATION-BASED LOOKBACK SELECTION
# ============================================================

validation_results = []

best_window = None

best_validation_rmse = np.inf

print("\n")
print("=" * 70)
print("TESTING LOOKBACK WINDOWS")
print("=" * 70)


for window in lookback_windows:

    print(
        "\n" + "-" * 70
    )

    print(
        f"Testing lookback window = "
        f"{window} days"
    )

    print(
        "-" * 70
    )


    # --------------------------------------------------------
    # Create sequences
    # --------------------------------------------------------

    X, y = create_sequences(
        train_scaled,
        window
    )

    print(
        "Sequence shape:",
        X.shape
    )


    # --------------------------------------------------------
    # Build model
    # --------------------------------------------------------

    model = build_lstm_model(
        window
    )


    # --------------------------------------------------------
    # Early stopping
    # --------------------------------------------------------

    early_stop = EarlyStopping(

        monitor="val_loss",

        patience=8,

        restore_best_weights=True
    )


    # --------------------------------------------------------
    # Train
    # --------------------------------------------------------

    history = model.fit(

        X,
        y,

        validation_split=0.10,

        epochs=60,

        batch_size=32,

        callbacks=[early_stop],

        shuffle=False,

        verbose=0
    )


    # --------------------------------------------------------
    # Validation portion
    # --------------------------------------------------------

    validation_size = max(
        1,
        int(len(X) * 0.10)
    )

    X_val = X[
        -validation_size:
    ]

    y_val = y[
        -validation_size:
    ]


    # --------------------------------------------------------
    # Validation prediction
    # --------------------------------------------------------

    y_val_pred_scaled = (
        model
        .predict(
            X_val,
            verbose=0
        )
        .ravel()
    )


    # --------------------------------------------------------
    # Convert back to USD
    # --------------------------------------------------------

    y_val_pred = (
        scaler_lstm
        .inverse_transform(
            y_val_pred_scaled.reshape(-1, 1)
        )
        .ravel()
    )

    y_val_actual = (
        scaler_lstm
        .inverse_transform(
            y_val.reshape(-1, 1)
        )
        .ravel()
    )


    # --------------------------------------------------------
    # Validation metrics
    # --------------------------------------------------------

    val_mae = mean_absolute_error(
        y_val_actual,
        y_val_pred
    )

    val_mse = mean_squared_error(
        y_val_actual,
        y_val_pred
    )

    val_rmse = sqrt(
        val_mse
    )


    print(
        f"Validation MAE:  "
        f"{val_mae:.4f}"
    )

    print(
        f"Validation MSE:  "
        f"{val_mse:.4f}"
    )

    print(
        f"Validation RMSE: "
        f"{val_rmse:.4f}"
    )


    # --------------------------------------------------------
    # Save results
    # --------------------------------------------------------

    validation_results.append({

        "Lookback": window,

        "MAE": val_mae,

        "MSE": val_mse,

        "RMSE": val_rmse
    })


    # --------------------------------------------------------
    # Select best window
    # --------------------------------------------------------

    if val_rmse < best_validation_rmse:

        best_validation_rmse = val_rmse

        best_window = window


# ============================================================
# 42. LOOKBACK COMPARISON
# ============================================================

validation_results_df = pd.DataFrame(
    validation_results
)

validation_results_df = (
    validation_results_df
    .sort_values(
        by="RMSE"
    )
    .reset_index(
        drop=True
    )
)

print("\n")
print("=" * 70)
print("LOOKBACK WINDOW COMPARISON")
print("=" * 70)

print(
    validation_results_df.to_string(
        index=False
    )
)

print("\n")
print("=" * 70)

print(
    f"BEST LOOKBACK WINDOW: "
    f"{best_window} DAYS"
)

print(
    f"BEST VALIDATION RMSE: "
    f"{best_validation_rmse:.4f}"
)

print(
    "=" * 70
)


# ============================================================
# 43. TRAIN FINAL LSTM USING BEST WINDOW
# ============================================================

window = best_window

print(
    "\nTraining final LSTM..."
)

print(
    f"Selected lookback window: "
    f"{window} days"
)


# ------------------------------------------------------------
# Create complete training sequences
# ------------------------------------------------------------

X_train_final, y_train_final = (
    create_sequences(
        train_scaled,
        window
    )
)


# ------------------------------------------------------------
# Build final model
# ------------------------------------------------------------

lstm_model = build_lstm_model(
    window
)


# ------------------------------------------------------------
# Early stopping
# ------------------------------------------------------------

early_stop_final = EarlyStopping(

    monitor="val_loss",

    patience=8,

    restore_best_weights=True
)


# ------------------------------------------------------------
# Train final model
# ------------------------------------------------------------

history_final = lstm_model.fit(

    X_train_final,

    y_train_final,

    validation_split=0.10,

    epochs=60,

    batch_size=32,

    callbacks=[
        early_stop_final
    ],

    shuffle=False,

    verbose=1
)


# ============================================================
# 44. CREATE LSTM TEST SEQUENCES
# ============================================================

# The first test observation needs the previous
# `window` observations from the training period.

combined_scaled = np.concatenate(

    [

        train_scaled[-window:],

        test_scaled

    ],

    axis=0
)


X_test, y_test = create_sequences(

    combined_scaled,

    window
)


print(
    "\nTest sequence shape:"
)

print(
    X_test.shape
)


# ============================================================
# 45. LSTM TEST PREDICTIONS
# ============================================================

y_pred_scaled = (
    lstm_model
    .predict(
        X_test,
        verbose=0
    )
    .ravel()
)


# Convert predictions back to USD

y_pred = (
    scaler_lstm
    .inverse_transform(
        y_pred_scaled.reshape(-1, 1)
    )
    .ravel()
)


# Convert actual values back to USD

y_test_actual = (
    scaler_lstm
    .inverse_transform(
        y_test.reshape(-1, 1)
    )
    .ravel()
)


# ============================================================
# 46. LSTM TEST METRICS
# ============================================================

lstm_mae = mean_absolute_error(
    y_test_actual,
    y_pred
)

lstm_mse = mean_squared_error(
    y_test_actual,
    y_pred
)

lstm_rmse = sqrt(
    lstm_mse
)

lstm_mape = np.mean(
    np.abs(
        (
            y_test_actual
            -
            y_pred
        )
        /
        np.where(
            y_test_actual == 0,
            1e-8,
            y_test_actual
        )
    )
) * 100


print("\n")
print("=" * 70)
print("FINAL LSTM TEST PERFORMANCE")
print("=" * 70)

print(
    f"Selected Lookback: "
    f"{window} days"
)

print(
    f"MAE:  {lstm_mae:.4f}"
)

print(
    f"MSE:  {lstm_mse:.4f}"
)

print(
    f"RMSE: {lstm_rmse:.4f}"
)

print(
    f"MAPE: {lstm_mape:.2f}%"
)


# ============================================================
# 47. TEST DATE INDEX
# ============================================================

test_dates_lstm = test_lstm.index


# Safety check
if len(y_pred) != len(test_dates_lstm):

    raise ValueError(
        "LSTM prediction length does not "
        "match test dates."
    )


# ============================================================
# 48. ACTUAL VS LSTM PREDICTED
# ============================================================

plt.figure(
    figsize=(14, 7)
)

plt.plot(
    train_lstm.index,
    train_lstm.values,
    label="Training"
)

plt.plot(
    test_lstm.index,
    test_lstm.values,
    label="Actual Test"
)

plt.plot(
    test_dates_lstm,
    y_pred,
    label="LSTM Predicted",
    linestyle="--"
)

plt.title(
    f"AAPL Close — LSTM "
    f"(Lookback = {window} Days)"
)

plt.xlabel("Date")
plt.ylabel("Price (USD)")

plt.legend()
plt.grid(True)

plt.show()


# ============================================================
# 49. VALIDATION LOSS CURVE
# ============================================================

plt.figure(
    figsize=(12, 6)
)

plt.plot(
    history_final.history["loss"],
    label="Training Loss"
)

plt.plot(
    history_final.history["val_loss"],
    label="Validation Loss"
)

plt.title(
    f"LSTM Training History "
    f"(Lookback = {window} Days)"
)

plt.xlabel("Epoch")
plt.ylabel("MSE Loss")

plt.legend()
plt.grid(True)

plt.show()


# ============================================================
# 50. PREPARE COMPLETE HISTORICAL DATA
# ============================================================

# Scale ALL historical observations using
# the scaler fitted ONLY on training data.

all_scaled_lstm = (
    scaler_lstm
    .transform(
        close_lstm.values.reshape(-1, 1)
    )
)


# ============================================================
# 51. LSTM FUTURE FORECAST
# ============================================================

future_steps = 126

print("\n")
print("=" * 70)
print("LSTM FUTURE FORECAST")
print("=" * 70)

print(
    f"Lookback window: "
    f"{window} days"
)

print(
    f"Forecast horizon: "
    f"{future_steps} business days"
)


# ------------------------------------------------------------
# Start with most recent `window` observations
# ------------------------------------------------------------

last_sequence = (
    all_scaled_lstm[-window:]
    .reshape(
        1,
        window,
        1
    )
)


future_scaled_lstm = []


# ------------------------------------------------------------
# Recursive forecasting
# ------------------------------------------------------------

for _ in range(
    future_steps
):

    next_prediction = (
        lstm_model
        .predict(
            last_sequence,
            verbose=0
        )[0, 0]
    )

    future_scaled_lstm.append(
        next_prediction
    )

    next_value = np.array(
        next_prediction
    ).reshape(
        1,
        1,
        1
    )

    # Remove oldest observation
    # and append new prediction

    last_sequence = np.concatenate(

        [

            last_sequence[:, 1:, :],

            next_value

        ],

        axis=1
    )


# ============================================================
# 52. CONVERT FUTURE FORECAST BACK TO PRICE
# ============================================================

future_prices_lstm = (

    scaler_lstm
    .inverse_transform(

        np.array(
            future_scaled_lstm
        ).reshape(-1, 1)

    )
    .ravel()
)


# ============================================================
# 53. FUTURE DATE INDEX
# ============================================================

future_index_lstm = pd.bdate_range(

    start=(
        close_lstm.index[-1]
        +
        pd.Timedelta(days=1)
    ),

    periods=future_steps,

    freq="B"
)


# ============================================================
# 54. FUTURE FORECAST DATAFRAME
# ============================================================

future_forecast_df = pd.DataFrame({

    "Date": future_index_lstm,

    "LSTM_Forecast": future_prices_lstm

})


print(
    "\nFirst 10 future predictions:"
)

print(
    future_forecast_df
    .head(10)
    .to_string(index=False)
)


print(
    "\nLast 10 future predictions:"
)

print(
    future_forecast_df
    .tail(10)
    .to_string(index=False)
)


# ============================================================
# 55. FUTURE FORECAST SUMMARY
# ============================================================

print("\n")
print("=" * 70)
print("FUTURE FORECAST SUMMARY")
print("=" * 70)

print(
    f"Last historical price: "
    f"${close_lstm.iloc[-1]:.2f}"
)

print(
    f"First forecasted price: "
    f"${future_prices_lstm[0]:.2f}"
)

print(
    f"Final forecasted price: "
    f"${future_prices_lstm[-1]:.2f}"
)


forecast_change = (

    (
        future_prices_lstm[-1]
        -
        close_lstm.iloc[-1]
    )
    /
    close_lstm.iloc[-1]

) * 100


print(
    f"Forecast change over horizon: "
    f"{forecast_change:.2f}%"
)


# ============================================================
# 56. FUTURE FORECAST PLOT
# ============================================================

plt.figure(
    figsize=(14, 7)
)

plt.plot(
    close_lstm.index,
    close_lstm.values,
    label="Historical"
)

plt.plot(
    future_index_lstm,
    future_prices_lstm,
    label=(
        f"LSTM Forecast "
        f"(Next ~6 Months, "
        f"Window={window})"
    ),
    linestyle="--"
)

plt.title(
    f"AAPL Close — LSTM Future Forecast "
    f"(Lookback = {window} Days)"
)

plt.xlabel("Date")
plt.ylabel("Price (USD)")

plt.legend()
plt.grid(True)

plt.show()


# ============================================================
# 57. SAVE LSTM RESULTS
# ============================================================

validation_results_df.to_csv(
    "lstm_lookback_comparison.csv",
    index=False
)

future_forecast_df.to_csv(
    "lstm_future_forecast.csv",
    index=False
)

print(
    "\nLSTM results saved successfully."
)


# ============================================================
# ============================================================
# PART D — FINAL MODEL COMPARISON
# ARIMA vs XGBOOST vs LSTM
# ============================================================
# ============================================================

print("\n")
print("=" * 80)
print("FINAL MODEL COMPARISON")
print("ARIMA vs XGBOOST vs LSTM")
print("=" * 80)


# ============================================================
# 58. PREPARE ARIMA PREDICTIONS
# ============================================================

arima_results = pd.DataFrame({

    "Actual": test.values,

    "ARIMA": arima_pred.values

}, index=test.index)


# ============================================================
# 59. PREPARE XGBOOST PREDICTIONS
# ============================================================

xgb_results = pd.DataFrame({

    "Actual": y_test_xgb.values,

    "XGBoost": xgb_pred

}, index=y_test_xgb.index)


# ============================================================
# 60. PREPARE LSTM PREDICTIONS
# ============================================================

lstm_results = pd.DataFrame({

    "Actual": y_test_actual,

    "LSTM": y_pred

}, index=test_dates_lstm)


# ============================================================
# 61. COMBINE ALL MODELS
# ============================================================

comparison_df = pd.concat(

    [

        arima_results[
            ["Actual", "ARIMA"]
        ],

        xgb_results[
            ["XGBoost"]
        ],

        lstm_results[
            ["LSTM"]
        ]

    ],

    axis=1
)


# ============================================================
# 62. REMOVE MISSING VALUES
# ============================================================

comparison_df = (

    comparison_df
    .dropna()
    .sort_index()

)


print(
    "\nCommon evaluation observations:"
)

print(
    len(comparison_df)
)


print(
    "\nEvaluation period:"
)

print(
    comparison_df.index.min().date(),
    "→",
    comparison_df.index.max().date()
)


# ============================================================
# 63. VERIFY ACTUAL PRICE ALIGNMENT
# ============================================================

actual_difference = np.max(

    np.abs(

        comparison_df["Actual"]
        -
        test
        .reindex(
            comparison_df.index
        )
        .values

    )
)


print(
    "\nMaximum actual-price alignment difference:"
)

print(
    actual_difference
)


if actual_difference > 1e-8:

    raise ValueError(
        "Actual prices are not aligned "
        "correctly across models."
    )


# ============================================================
# 64. MODEL METRICS FUNCTION
# ============================================================

def calculate_model_metrics(
    actual,
    predicted
):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    mae = mean_absolute_error(
        actual,
        predicted
    )

    mse = mean_squared_error(
        actual,
        predicted
    )

    rmse = sqrt(
        mse
    )

    denominator = np.where(
        actual == 0,
        1e-8,
        actual
    )

    mape = np.mean(
        np.abs(
            (
                actual
                -
                predicted
            )
            /
            denominator
        )
    ) * 100

    return (
        mae,
        mse,
        rmse,
        mape
    )


# ============================================================
# 65. CALCULATE METRICS FOR EACH MODEL
# ============================================================

actual = comparison_df[
    "Actual"
].values

models = [
    "ARIMA",
    "XGBoost",
    "LSTM"
]

results = []


for model_name in models:

    predicted = comparison_df[
        model_name
    ].values

    mae, mse, rmse, mape = (
        calculate_model_metrics(
            actual,
            predicted
        )
    )

    results.append({

        "Model": model_name,

        "MAE": mae,

        "MSE": mse,

        "RMSE": rmse,

        "MAPE (%)": mape

    })


# ============================================================
# 66. CREATE RESULTS TABLE
# ============================================================

comparison_results = pd.DataFrame(
    results
)

comparison_results = (

    comparison_results
    .sort_values(
        by="RMSE",
        ascending=True
    )
    .reset_index(
        drop=True
    )

)


print("\n")
print("=" * 80)
print("MODEL PERFORMANCE")
print("=" * 80)

print(
    comparison_results.to_string(
        index=False
    )
)


# ============================================================
# 67. IDENTIFY BEST MODEL
# ============================================================

best_model = (
    comparison_results
    .iloc[0]["Model"]
)

best_rmse = (
    comparison_results
    .iloc[0]["RMSE"]
)

best_mae = (
    comparison_results
    .iloc[0]["MAE"]
)


print("\n")
print("=" * 80)
print("BEST MODEL")
print("=" * 80)

print(
    f"Best Model based on RMSE: "
    f"{best_model}"
)

print(
    f"Best RMSE: "
    f"{best_rmse:.4f}"
)

print(
    f"Best MAE: "
    f"{best_mae:.4f}"
)


# ============================================================
# 68. RMSE IMPROVEMENT OVER ARIMA
# ============================================================

arima_rmse_final = (

    comparison_results.loc[

        comparison_results["Model"]
        == "ARIMA",

        "RMSE"

    ].iloc[0]

)


print("\n")
print("=" * 80)
print("IMPROVEMENT OVER ARIMA")
print("=" * 80)


for model_name in [
    "XGBoost",
    "LSTM"
]:

    model_rmse = (

        comparison_results.loc[

            comparison_results["Model"]
            == model_name,

            "RMSE"

        ].iloc[0]

    )

    improvement = (

        (
            arima_rmse_final
            -
            model_rmse
        )
        /
        arima_rmse_final

    ) * 100

    print(

        f"{model_name}: "
        f"{improvement:.2f}% RMSE improvement "
        f"over ARIMA"

    )


# ============================================================
# 69. ACTUAL VS ALL MODEL PREDICTIONS
# ============================================================

plt.figure(
    figsize=(15, 8)
)

plt.plot(

    comparison_df.index,

    comparison_df["Actual"],

    label="Actual",

    linewidth=2
)

plt.plot(

    comparison_df.index,

    comparison_df["ARIMA"],

    label="ARIMA",

    linestyle="--"
)

plt.plot(

    comparison_df.index,

    comparison_df["XGBoost"],

    label="XGBoost",

    linestyle="--"
)

plt.plot(

    comparison_df.index,

    comparison_df["LSTM"],

    label=f"LSTM ({window}-day window)",

    linestyle="--"
)

plt.title(
    "AAPL — ARIMA vs XGBoost vs LSTM"
)

plt.xlabel(
    "Date"
)

plt.ylabel(
    "Closing Price (USD)"
)

plt.legend()

plt.grid(True)

plt.show()


# ============================================================
# 70. RMSE COMPARISON
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.bar(

    comparison_results["Model"],

    comparison_results["RMSE"]

)

plt.title(
    "Model Comparison — RMSE"
)

plt.xlabel(
    "Model"
)

plt.ylabel(
    "RMSE"
)

plt.grid(
    axis="y"
)

plt.show()


# ============================================================
# 71. MAE COMPARISON
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.bar(

    comparison_results["Model"],

    comparison_results["MAE"]

)

plt.title(
    "Model Comparison — MAE"
)

plt.xlabel(
    "Model"
)

plt.ylabel(
    "MAE"
)

plt.grid(
    axis="y"
)

plt.show()


# ============================================================
# 72. MAPE COMPARISON
# ============================================================

plt.figure(
    figsize=(10, 6)
)

plt.bar(

    comparison_results["Model"],

    comparison_results["MAPE (%)"]

)

plt.title(
    "Model Comparison — MAPE"
)

plt.xlabel(
    "Model"
)

plt.ylabel(
    "MAPE (%)"
)

plt.grid(
    axis="y"
)

plt.show()


# ============================================================
# 73. SAVE MODEL PERFORMANCE
# ============================================================

comparison_results.to_csv(
    "AAPL_Final_Model_Comparison.csv",
    index=False
)


# ============================================================
# 74. SAVE ALL TEST PREDICTIONS
# ============================================================

comparison_df.to_csv(
    "AAPL_All_Model_Test_Predictions.csv"
)


# ============================================================
# 75. SAVE LOOKBACK RESULTS
# ============================================================

validation_results_df.to_csv(
    "lstm_lookback_comparison.csv",
    index=False
)


# ============================================================
# 76. SAVE FUTURE FORECAST
# ============================================================

future_forecast_df.to_csv(
    "lstm_future_forecast.csv",
    index=False
)


# ============================================================
# 77. FINAL SUMMARY
# ============================================================

print("\n")
print("=" * 80)
print("FILES SAVED")
print("=" * 80)

print(
    "1. AAPL_Final_Model_Comparison.csv"
)

print(
    "2. AAPL_All_Model_Test_Predictions.csv"
)

print(
    "3. lstm_lookback_comparison.csv"
)

print(
    "4. lstm_future_forecast.csv"
)


print("\n")
print("=" * 80)
print("FINAL SUMMARY")
print("=" * 80)

print(
    comparison_results.to_string(
        index=False
    )
)

print("\n")

print(
    f"Best model: "
    f"{best_model}"
)

print(
    f"Best RMSE: "
    f"{best_rmse:.4f}"
)

print(
    f"Best MAE: "
    f"{best_mae:.4f}"
)

print(
    f"Selected LSTM lookback: "
    f"{window} days"
)

print("\n")
print("=" * 80)
print("FINAL MODEL COMPARISON COMPLETED")
print("=" * 80)