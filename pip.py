import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')

# Function to load data
def load_data(file):
    if file.name.endswith('.xlsx'):
        df = pd.read_excel(file)
    elif file.name.endswith('.csv'):
        df = pd.read_csv(file)
    else:
        st.error("Unsupported file type. Upload Excel or CSV.")
        return None
    df.columns = df.columns.str.lower()
    if 'date' not in df.columns or 'close' not in df.columns:
        st.error("Data must have 'date' and 'close' columns.")
        return None
    df['date'] = pd.to_datetime(df['date'])
    return df.sort_values('date').reset_index(drop=True)

# Function to add features
def add_features(df):
    df = df.copy()
    df['return'] = np.log(df['close'] / df['close'].shift(1))
    df['volatility'] = df['return'].rolling(10).std()
    df['ma20'] = df['close'].rolling(20).mean()
    df['ma50'] = df['close'].rolling(50).mean()
    df.dropna(inplace=True)
    return df

# Function to plot EDA (enhanced with Plotly)
def plot_eda(df):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df['date'], y=df['close'], mode='lines', name='Close Price'))
    fig.add_trace(go.Scatter(x=df['date'], y=df['ma20'], mode='lines', name='MA20', line=dict(dash='dash')))
    fig.add_trace(go.Scatter(x=df['date'], y=df['ma50'], mode='lines', name='MA50', line=dict(dash='dot')))
    fig.update_layout(title="Price Evolution with Moving Averages", xaxis_title="Date", yaxis_title="Price")
    return fig

# Function to apply scenarios (improved for realism)
def apply_scenario(df, scenario):
    df = df.copy()
    if scenario == "Crash":
        df['close'] *= 0.6  # Sudden drop
    elif scenario == "Bull":
        df['close'] *= 1.2  # Sudden rise
    elif scenario == "Volatile":
        # Apply daily random changes for realism
        changes = np.random.normal(0, 0.02, len(df))  # 2% daily volatility
        df['close'] = df['close'] * (1 + changes).cumprod()
    return df

# Function to evaluate regression
def evaluate_regression(y_true, y_pred):
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred))
    }

# Function to get ML model (enhanced with tuning)
def get_ml_model(name):
    if name == "RandomForest":
        model = RandomForestRegressor()
        param_grid = {'n_estimators': [100, 300], 'max_depth': [10, None]}
    elif name == "XGBoost":
        model = XGBRegressor()
        param_grid = {'n_estimators': [100, 300], 'learning_rate': [0.1, 0.3]}
    elif name == "LightGBM":
        model = LGBMRegressor()
        param_grid = {'n_estimators': [100, 300], 'learning_rate': [0.1, 0.3]}
    elif name == "SVR":
        model = SVR()
        param_grid = {'C': [1, 10], 'kernel': ['rbf', 'linear']}
    elif name == "LinearRegression":
        return LinearRegression()  # No tuning needed
    elif name == "Ridge":
        model = Ridge()
        param_grid = {'alpha': [0.1, 1.0]}
    else:
        return None
    if name != "LinearRegression":
        grid = GridSearchCV(model, param_grid, cv=3, scoring='neg_mean_squared_error')
        return grid
    return model

# Function for LSTM model (enhanced)
def lstm_model(input_shape):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(32),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

# Function for GRU model (enhanced)
def gru_model(input_shape):
    model = Sequential([
        GRU(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        GRU(32),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    return model

# Function to prepare data for DL models
def prepare_dl_data(X, y, time_steps=10):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_seq, y_seq = [], []
    for i in range(len(X_scaled) - time_steps):
        X_seq.append(X_scaled[i:i+time_steps])
        y_seq.append(y.iloc[i+time_steps])
    return np.array(X_seq), np.array(y_seq), scaler

# Main Streamlit App
st.set_page_config(layout="wide", page_title="🚀 AI Stock Prediction Platform")
st.title("🚀 AI Stock Prediction Platform")

# Sidebar for inputs
with st.sidebar:
    st.header("Inputs")
    file = st.file_uploader("Upload Excel or CSV", type=["xlsx", "csv"])
    model_choice = st.selectbox("Choose Model", ["RandomForest", "XGBoost", "LightGBM", "SVR", "LinearRegression", "Ridge", "LSTM", "GRU"])
    scenario = st.selectbox("Market Scenario", ["Normal", "Crash", "Bull", "Volatile"])
    forecast_days = st.slider("Forecast Days (for DL models)", 1, 30, 5)

# Tabs for organization
tab1, tab2, tab3 = st.tabs(["EDA & Data", "Training & Evaluation", "Forecasting"])

if file:
    df = load_data(file)
    if df is None:
        st.stop()
    
    with tab1:
        st.subheader("Exploratory Data Analysis")
        st.plotly_chart(plot_eda(df), use_container_width=True)
        st.dataframe(df.head())
    
    # Apply scenario and features
    df = apply_scenario(df, scenario)
    df = add_features(df)
    
    if len(df) < 50:
        st.error("Not enough data after processing. Need at least 50 rows.")
        st.stop()
    
    X = df.drop(columns=["close", "date"])
    y = df["close"]
    
    with tab2:
        st.subheader("Model Training & Evaluation")
        if st.button("Run Full Pipeline"):
            with st.spinner("Training model..."):
                if model_choice in ["LSTM", "GRU"]:
                    X_seq, y_seq, scaler = prepare_dl_data(X, y)
                    X_train, X_test, y_train, y_test = train_test_split(X_seq, y_seq, test_size=0.2, random_state=42)
                    if model_choice == "LSTM":
                        model = lstm_model((X_train.shape[1], X_train.shape[2]))
                    else:
                        model = gru_model((X_train.shape[1], X_train.shape[2]))
                    early_stop = EarlyStopping(monitor='val_loss', patience=10)
                    model.fit(X_train, y_train, epochs=50, batch_size=32, validation_split=0.2, callbacks=[early_stop], verbose=0)
                    preds = model.predict(X_test).flatten()
                    metrics = evaluate_regression(y_test, preds)
                else:
                    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
                    model = get_ml_model(model_choice)
                    if hasattr(model, 'fit'):
                        model.fit(X_train, y_train)
                    else:
                        model.fit(X_train, y_train)
                        model = model.best_estimator_
                    preds = model.predict(X_test)
                    metrics = evaluate_regression(y_test, preds)
                
                st.success("Model trained!")
                st.json(metrics)
                
                # Prediction plot
                fig = go.Figure()
                fig.add_trace(go.Scatter(y=y_test.values, mode='lines', name='Actual'))
                fig.add_trace(go.Scatter(y=preds, mode='lines', name='Predicted'))
                fig.update_layout(title="Actual vs Predicted", xaxis_title="Index", yaxis_title="Price")
                st.plotly_chart(fig)
                
                # Feature importance (for tree-based models)
                if model_choice in ["RandomForest", "XGBoost", "LightGBM"] and hasattr(model, 'feature_importances_'):
                    importances = model.feature_importances_
                    feat_df = pd.DataFrame({'Feature': X.columns, 'Importance': importances}).sort_values('Importance', ascending=False)
                    st.bar_chart(feat_df.set_index('Feature'))
    
    with tab3:
        st.subheader("Future Forecasting (DL Models Only)")
        if model_choice in ["LSTM", "GRU"] and 'model' in locals():
            if st.button("Generate Forecast"):
                # Simple forecast by extending sequences
                last_seq = X_seq[-1:]  # Last sequence
                forecast = []
                for _ in range(forecast_days):
                    pred = model.predict(last_seq)[0][0]
                    forecast.append(pred)
                    # Update sequence (simplified)
                    new_seq = np.roll(last_seq, -1, axis=1)
                    new_seq[0, -1, 0] = pred  # Assume first feature is key
                    last_seq = new_seq
                st.line_chart(pd.DataFrame({'Forecast': forecast}))
                st.download_button("Download Forecast", pd.DataFrame({'Day': range(1, forecast_days+1), 'Predicted Price': forecast}).to_csv(index=False), "forecast.csv")
        else:
            st.info("Forecasting available for LSTM/GRU models after training.")
else:
    st.info("Upload a file to get started!")