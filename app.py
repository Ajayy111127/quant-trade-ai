import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import math
import requests
from bs4 import BeautifulSoup
from datetime import date, timedelta
from transformers import pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout
from tensorflow.keras.optimizers import Adam

# ==========================================
# 1. PAGE CONFIGURATION & SETUP
# ==========================================
st.set_page_config(page_title="QuantTrade Terminal", layout="wide", initial_sidebar_state="collapsed")

# Custom CSS to make it look cleaner like TradingView
st.markdown("""
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 0rem; }
    div[data-testid="stMetricValue"] { font-size: 2.5rem; font-weight: bold; }
    </style>
""", unsafe_allow_html=True)

# Ticker Database
TICKERS = {
    "NIFTY 50": "^NSEI",
    "BANK NIFTY": "^NSEBANK",
    "SENSEX": "^BSESN",
    "SPX 500": "^GSPC",
    "RELIANCE": "RELIANCE.NS",
    "TCS": "TCS.NS",
    "HDFCBANK": "HDFCBANK.NS",
    "INFY": "INFY.NS",
    "AAPL": "AAPL",
    "TSLA": "TSLA",
}

WATCHLIST_SYMBOLS = ["NIFTY 50", "BANK NIFTY", "SENSEX", "SPX 500", "RELIANCE"]

# ==========================================
# 2. CACHED DATA FUNCTIONS
# ==========================================
@st.cache_resource
def load_sentiment_model():
    return pipeline("sentiment-analysis", model="ProsusAI/finbert")

@st.cache_data(ttl=900) # Cache for 15 mins for pseudo-live updates
def fetch_stock_data(ticker, start_date, end_date, interval="1d"):
    df = yf.download(ticker, start=start_date, end=end_date, interval=interval)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.ffill(inplace=True) 
    return df

@st.cache_data(ttl=300)
def get_watchlist_data():
    """Fetches quick data for the right-side watchlist panel."""
    data = []
    for name in WATCHLIST_SYMBOLS:
        ticker = TICKERS[name]
        try:
            df = yf.download(ticker, period="5d")
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            
            if len(df) >= 2:
                last_price = df['Close'].iloc[-1]
                prev_price = df['Close'].iloc[-2]
                chg = last_price - prev_price
                chg_pct = (chg / prev_price) * 100
                data.append({"Symbol": name, "Last": last_price, "Chg": chg, "Chg%": chg_pct})
        except:
            pass
    return pd.DataFrame(data)

# AI Preprocessing (Kept from your original code)
def preprocess_data(df, look_back=60):
    rsi = RSIIndicator(close=df['Close'].squeeze(), window=14)
    df['RSI'] = rsi.rsi()
    df.dropna(inplace=True)
    data = df.filter(['Close', 'Volume', 'RSI']).values
    
    close_scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_close = close_scaler.fit_transform(data[:, 0].reshape(-1, 1))
    
    feature_scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_features = feature_scaler.fit_transform(data)
    scaled_features[:, 0] = scaled_close[:, 0]
    
    X, y = [], []
    for i in range(look_back, len(scaled_features)):
        X.append(scaled_features[i-look_back:i, :])
        y.append(scaled_features[i, 0])
        
    X, y = np.array(X), np.array(y)
    train_size = int(len(X) * 0.8)
    return X[:train_size], y[:train_size], X[train_size:], y[train_size:], close_scaler

def build_model(input_shape):
    model = Sequential()
    model.add(LSTM(units=128, return_sequences=True, input_shape=(input_shape[1], input_shape[2])))
    model.add(Dropout(0.2))
    model.add(LSTM(units=96, return_sequences=False))
    model.add(Dropout(0.2))
    model.add(Dense(units=32, activation='relu'))
    model.add(Dense(units=1))
    model.compile(optimizer=Adam(learning_rate=0.01), loss='mean_squared_error')
    return model

# ==========================================
# 3. TOP NAVIGATION & LAYOUT
# ==========================================
# Top Navigation Tabs replace the Sidebar
tab_market, tab_ai, tab_sentiment = st.tabs(["📈 Market Summary", "🤖 AI Engine & Backtest", "📰 News & Sentiment"])

# Global Time variables
end_date = date.today()
start_date = end_date - timedelta(days=365) # 1 Year default

# ------------------------------------------
# TAB 1: TRADINGVIEW MARKET SUMMARY
# ------------------------------------------
with tab_market:
    # Build the 2-Column TradingView Layout (70% Chart, 30% Watchlist)
    col_chart, col_watchlist = st.columns([7, 3])
    
    with col_watchlist:
        st.subheader("Watchlist")
        
        # 1. Display Watchlist DataFrame
        wl_df = get_watchlist_data()
        if not wl_df.empty:
            # Format dataframe for display
            display_df = wl_df.copy()
            display_df['Last'] = display_df['Last'].map('{:,.2f}'.format)
            display_df['Chg'] = display_df['Chg'].map('{:+.2f}'.format)
            display_df['Chg%'] = display_df['Chg%'].map('{:+.2f}%'.format)
            st.dataframe(display_df, hide_index=True, use_container_width=True)
            
        st.markdown("---")
        
        # 2. Main Control Selector (Replaces Sidebar)
        st.write("**Asset Explorer**")
        selected_company = st.selectbox("Symbol", list(TICKERS.keys()), index=0, label_visibility="collapsed")
        ticker_symbol = TICKERS[selected_company]
        timeframe = st.selectbox("Timeframe", ["1d", "1wk", "1mo", "1h", "15m"], index=0)
        
        currency = "₹" if ".NS" in ticker_symbol or "^NSE" in ticker_symbol or "^BSE" in ticker_symbol else "$"

    with col_chart:
        # Fetch Data for selected asset
        df = fetch_stock_data(ticker_symbol, start_date, end_date, timeframe)
        
        if not df.empty and len(df) > 1:
            current_price = float(df['Close'].iloc[-1].item())
            prev_price = float(df['Close'].iloc[-2].item())
            price_change = current_price - prev_price
            pct_change = (price_change / prev_price) * 100
            
            st.markdown(f"### {selected_company} Market Summary")
            
            # Big Display Number matching the screenshot
            delta_color = "normal" if price_change >= 0 else "inverse"
            st.metric(label=f"{selected_company} • {timeframe.upper()}", 
                      value=f"{currency}{current_price:,.2f}", 
                      delta=f"{price_change:+.2f} ({pct_change:+.2f}%)",
                      delta_color=delta_color)

            # Build the Filled Area Chart (TradingView Style)
            fig = go.Figure()
            
            # Use TradingView Teal (#089981) for Green/Up, Red (#F23645) for Down
            line_color = '#089981' if price_change >= 0 else '#F23645'
            fill_color = 'rgba(8, 153, 129, 0.1)' if price_change >= 0 else 'rgba(242, 54, 69, 0.1)'

            fig.add_trace(go.Scatter(
                x=df.index, 
                y=df['Close'].squeeze(), 
                fill='tozeroy', 
                mode='lines', 
                line=dict(color=line_color, width=2),
                fillcolor=fill_color,
                name="Price"
            ))

            fig.update_layout(
                height=500,
                margin=dict(l=0, r=0, t=10, b=0),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                xaxis=dict(showgrid=False, visible=False), # Hide X axis for clean look
                yaxis=dict(showgrid=True, gridcolor='rgba(128,128,128,0.2)', side='right'), # Put Y axis on right
                hovermode='x unified'
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Not enough data to display chart. Try a different timeframe.")

# ------------------------------------------
# TAB 2: AI ENGINE & BACKTESTING
# ------------------------------------------
with tab_ai:
    ai_col1, ai_col2 = st.columns([1, 3])
    
    with ai_col1:
        st.subheader("Engine Controls")
        st.write(f"Target: **{selected_company}**")
        st.markdown("---")
        st.write("**Risk Parameters**")
        risk_per_trade = st.slider("Risk Per Trade (%)", 1.0, 10.0, 2.0, step=0.5) / 100
        stop_loss_pct = st.slider("Stop Loss (%)", 1.0, 10.0, 2.0, step=0.5) / 100
        take_profit_pct = st.slider("Take Profit (%)", 2.0, 20.0, 4.0, step=0.5) / 100
        
        train_btn = st.button("Initialize & Train AI", type="primary", use_container_width=True)

    with ai_col2:
        if train_btn:
            # Force 1D interval for AI Training
            ai_df = fetch_stock_data(ticker_symbol, start_date, end_date, interval="1d")
            
            with st.spinner("Processing tensors and training LSTM..."):
                X_train, y_train, X_test, y_test, close_scaler = preprocess_data(ai_df.copy())
                model = build_model(X_train.shape)
                model.fit(X_train, y_train, batch_size=32, epochs=15, verbose=0)
                
                predictions = model.predict(X_test)
                predictions = close_scaler.inverse_transform(predictions)
                y_test_scaled = close_scaler.inverse_transform(y_test.reshape(-1, 1))
                valid_dates = ai_df.index[-len(predictions):]
                
                # Predict Tomorrow
                last_60_days_df = ai_df.tail(60).copy()
                rsi = RSIIndicator(close=last_60_days_df['Close'].squeeze(), window=14)
                last_60_days_df['RSI'] = rsi.rsi()
                last_60_days_df.bfill(inplace=True) 
                
                last_60_data = last_60_days_df.filter(['Close', 'Volume', 'RSI']).values
                feature_scaler = MinMaxScaler(feature_range=(0, 1))
                scaled_last_60 = feature_scaler.fit_transform(last_60_data)
                scaled_last_60[:, 0] = close_scaler.transform(last_60_data[:, 0].reshape(-1, 1))[:, 0]
                
                future_pred_scaled = model.predict(np.array([scaled_last_60]))
                tomorrow_price = close_scaler.inverse_transform(future_pred_scaled)[0][0]
                current_price = ai_df['Close'].iloc[-1].item()
                projected_change = tomorrow_price - current_price

                # Output
                st.subheader("🔮 AI Future Forecast & Backtest Results")
                
                c1, c2, c3 = st.columns(3)
                c1.metric("Predicted Price (Tomorrow)", f"{currency}{tomorrow_price:,.2f}")
                c2.metric("Projected Change", f"{currency}{projected_change:,.2f}")
                
                rmse = math.sqrt(mean_squared_error(y_test_scaled, predictions))
                c3.metric("AI Error Margin (RMSE)", f"{rmse:.2f}")

                # Chart
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=valid_dates, y=y_test_scaled.flatten(), mode='lines', name='Actual', line=dict(color='#089981')))
                fig.add_trace(go.Scatter(x=valid_dates, y=predictions.flatten(), mode='lines', name='AI Prediction', line=dict(color='#F23645')))
                fig.update_layout(height=400, margin=dict(l=0, r=0, t=30, b=0), plot_bgcolor='rgba(0,0,0,0)')
                st.plotly_chart(fig, use_container_width=True)
                
                st.success("Training and Risk Simulation Complete. (See sidebar for export logs).")
        else:
            st.info("👈 Click 'Initialize & Train AI' in the panel to run the deep learning models.")

# ------------------------------------------
# TAB 3: SENTIMENT ANALYSIS
# ------------------------------------------
with tab_sentiment:
    st.subheader(f"News & Sentiment for {selected_company}")
    
    analyzer = load_sentiment_model()
    with st.spinner("Scraping financial news and running NLP..."):
        # We need a clean ticker for Google Finance (e.g., RELIANCE instead of RELIANCE.NS)
        clean_ticker = ticker_symbol.replace(".NS", "").replace("^", "")
        
        try:
            url = f'https://www.google.com/finance/quote/{clean_ticker}:NSE' if ".NS" in ticker_symbol or "^NSE" in ticker_symbol else f'https://www.google.com/finance/quote/{clean_ticker}:NASDAQ'
            response = requests.get(url)
            soup = BeautifulSoup(response.text, 'html.parser')
            headlines = [item.text for item in soup.find_all('div', class_='Yfwt5')][:10]
            
            if headlines:
                results = analyzer(headlines)
                score_map = {"positive": 1.0, "neutral": 0.0, "negative": -1.0}
                total_score = sum(score_map[res['label']] * res['score'] for res in results)
                score = total_score / len(headlines)
                
                # Gauge
                fig = go.Figure(go.Indicator(
                    mode = "gauge+number",
                    value = score,
                    domain = {'x': [0, 1], 'y': [0, 1]},
                    title = {'text': "AI Sentiment Score"},
                    gauge = {
                        'axis': {'range': [-1, 1]},
                        'bar': {'color': "darkblue"},
                        'steps': [
                            {'range': [-1, -0.2], 'color': "#F23645"},
                            {'range': [-0.2, 0.2], 'color': "gray"},
                            {'range': [0.2, 1], 'color': "#089981"}],
                    }
                ))
                fig.update_layout(height=300)
                st.plotly_chart(fig, use_container_width=True)
                
                st.write("**Latest Headlines Analyzed:**")
                for i, news in enumerate(headlines):
                    st.markdown(f"> {i+1}. {news}")
            else:
                st.warning("Could not fetch recent headlines right now.")
        except Exception as e:
            st.error(f"Sentiment Analysis failed: {e}")