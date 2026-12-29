
import streamlit as st
import pandas as pd
import plotly.express as px
import requests
import time
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="Stock Market Tracker", page_icon="📈", layout="wide")

PURPLE = "#800080"
DARK_PURPLE = "#5B005B"
BLUE = "#2563EB"
RED = "#DC2626"
YELLOW = "#EAB308"
GREEN = "#16A34A"
CHART_COLORS = [BLUE, RED, YELLOW, GREEN]

st.markdown("""
<style>
.stApp {background-color:#FFFFFF;}
.block-container {padding-top:2rem;padding-bottom:2rem;}
.main-title {font-size:36px;font-weight:800;color:#800080;}
.subtitle {color:#64748B;font-size:16px;}
h1,h2,h3 {color:#800080 !important;}
h4,h5,h6 {color:#000000 !important;}
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3,
section[data-testid="stSidebar"] h4 {color:#000000 !important;}
label,[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p {color:#000000 !important;}
div[data-testid="stMetric"] {
background-color:#FFFFFF;
border:2px solid #800080;
padding:18px;
border-radius:14px;
box-shadow:0 3px 8px rgba(128,0,128,0.10);
}
div[data-testid="stMetricLabel"],
div[data-testid="stMetricLabel"] p {
color:#000000 !important;
font-weight:600;
}
div[data-testid="stMetricValue"] {
color:#000000 !important;
font-weight:700;
}
section[data-testid="stSidebar"] {background-color:#F5EEFF;}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label {color:#000000 !important;}
.stButton > button {
background-color:#800080;
color:white;
border-radius:8px;
border:none;
font-weight:600;
}
.stButton > button:hover {
background-color:#5B005B;
color:white;
border:none;
}
.stDownloadButton > button {
background-color:#EAB308;
color:#172554;
border-radius:8px;
font-weight:600;
border:none;
}
hr {border-color:#D8B4FE;}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-title">📈 Stock Market Tracker</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Track stock prices, analyse historical trends and compare companies.</div>', unsafe_allow_html=True)
st.divider()

st.sidebar.title("Dashboard Settings")
api_key = st.sidebar.text_input("Alpha Vantage API Key", type="password")
st.sidebar.markdown("---")
st.sidebar.subheader("Stock Search")
stock_symbol = st.sidebar.text_input("Enter Stock Symbol", value="IBM").strip().upper()
search_button = st.sidebar.button("Search Stock", use_container_width=True)
st.sidebar.markdown("---")
st.sidebar.caption("Data Provider: Alpha Vantage")
st.sidebar.caption("Historical daily stock data")

@st.cache_data(ttl=3600)
def fetch_stock_data(stock, key):
    url = "https://www.alphavantage.co/query"
    params = {
        "function": "TIME_SERIES_DAILY",
        "symbol": stock,
        "apikey": key
    }
    try:
        time.sleep(1)
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        result = response.json()

        if "Error Message" in result:
            return None, result["Error Message"]
        if "Note" in result:
            return None, result["Note"]
        if "Information" in result:
            return None, result["Information"]

        time_series = result.get("Time Series (Daily)")
        if not time_series:
            return None, "No stock data found. Check the stock symbol or API key."

        df = pd.DataFrame.from_dict(time_series, orient="index")
        df.index = pd.to_datetime(df.index)
        df = df.rename(columns={
            "1. open": "Open",
            "2. high": "High",
            "3. low": "Low",
            "4. close": "Close",
            "5. volume": "Volume"
        })

        for column in ["Open", "High", "Low", "Close", "Volume"]:
            df[column] = pd.to_numeric(df[column], errors="coerce")

        df = df.sort_index().dropna()
        df["SMA_20"] = df["Close"].rolling(20).mean()
        df["SMA_50"] = df["Close"].rolling(50).mean()
        df["Daily Return (%)"] = df["Close"].pct_change() * 100
        df["Volatility (20-day)"] = df["Daily Return (%)"].rolling(20).std()

        return df, None

    except requests.exceptions.RequestException as e:
        return None, f"Network error: {e}"
    except Exception as e:
        return None, f"Something went wrong: {e}"

def predict_stock_price(df):
    close = df["Close"].dropna()

    features = pd.DataFrame({
        f"Lag_{i}": close.shift(i)
        for i in range(1, 6)
    })

    dataset = features.join(close.rename("Target")).dropna()

    if len(dataset) < 12:
        return None, "Not enough historical data to train the prediction model."

    X = dataset.drop(columns=["Target"])
    y = dataset["Target"]

    split_index = int(len(dataset) * 0.8)
    X_train = X.iloc[:split_index]
    X_test = X.iloc[split_index:]
    y_train = y.iloc[:split_index]
    y_test = y.iloc[split_index:]

    model = LinearRegression()
    model.fit(X_train, y_train)

    test_predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, test_predictions)
    r2 = r2_score(y_test, test_predictions) if len(y_test) >= 2 else None

    final_model = LinearRegression()
    final_model.fit(X, y)

    latest_features = pd.DataFrame(
        [[close.iloc[-i] for i in range(1, 6)]],
        columns=X.columns
    )

    next_prediction = final_model.predict(latest_features)[0]

    results = pd.DataFrame({
        "Actual Price": y_test,
        "Predicted Price": test_predictions
    }, index=y_test.index)

    return {
        "prediction": next_prediction,
        "mae": mae,
        "r2": r2,
        "results": results
    }, None

if "stock_data" not in st.session_state:
    st.session_state.stock_data = None
if "stock_symbol" not in st.session_state:
    st.session_state.stock_symbol = None
if "comparison_data" not in st.session_state:
    st.session_state.comparison_data = None

if search_button:
    if not api_key:
        st.error("Please enter your Alpha Vantage API key.")
    elif not stock_symbol:
        st.error("Please enter a stock symbol.")
    else:
        with st.spinner("Fetching stock market data..."):
            data, error = fetch_stock_data(stock_symbol, api_key)
        if error:
            st.error(error)
        else:
            st.session_state.stock_data = data
            st.session_state.stock_symbol = stock_symbol
            st.success(f"Successfully loaded {stock_symbol} stock data!")

if st.session_state.stock_data is not None:
    df = st.session_state.stock_data
    symbol = st.session_state.stock_symbol

    st.subheader(f"Stock Overview: {symbol}")

    latest = df.iloc[-1]
    previous = df.iloc[-2] if len(df) > 1 else None
    latest_close = latest["Close"]
    daily_change = latest_close - previous["Close"] if previous is not None else 0
    percentage_change = (daily_change / previous["Close"]) * 100 if previous is not None and previous["Close"] != 0 else 0

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Latest Close", f"${latest_close:,.2f}")
    col2.metric("Daily Change", f"${daily_change:,.2f}", f"{percentage_change:.2f}%")
    col3.metric("Day High", f"${latest['High']:,.2f}")
    col4.metric("Day Low", f"${latest['Low']:,.2f}")
    col5.metric("Opening Price", f"${latest['Open']:,.2f}")

    st.divider()
    st.subheader("Technical Indicators")

    sma20 = latest["SMA_20"]
    sma50 = latest["SMA_50"]
    daily_return = latest["Daily Return (%)"]
    volatility = latest["Volatility (20-day)"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("20-Day SMA", f"${sma20:,.2f}" if pd.notna(sma20) else "N/A")
    col2.metric("50-Day SMA", f"${sma50:,.2f}" if pd.notna(sma50) else "N/A")
    col3.metric("Daily Return", f"{daily_return:.2f}%" if pd.notna(daily_return) else "N/A")
    col4.metric("20-Day Volatility", f"{volatility:.2f}%" if pd.notna(volatility) else "N/A")

    st.divider()
    st.subheader("Historical Stock Performance")

    min_date = df.index.min().date()
    max_date = df.index.max().date()
    date_range = st.date_input("Select Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)

    if len(date_range) == 2:
        start_date, end_date = date_range
        filtered_df = df.loc[(df.index.date >= start_date) & (df.index.date <= end_date)]
    else:
        filtered_df = df

    if not filtered_df.empty:
        fig = px.line(
            filtered_df,
            x=filtered_df.index,
            y="Close",
            title=f"{symbol} Closing Price History",
            labels={"x": "Date", "Close": "Closing Price (USD)"}
        )
        fig.update_traces(line=dict(color=BLUE, width=3))
        fig.update_layout(template="plotly_white", height=450, hovermode="x unified", margin=dict(l=20, r=20, t=60, b=20), title_font=dict(color=PURPLE, size=20))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.warning("No data available for the selected date range.")

    st.subheader("Moving Average Analysis")

    if not filtered_df.empty:
        sma_fig = px.line(
            filtered_df,
            x=filtered_df.index,
            y=["Close", "SMA_20", "SMA_50"],
            color_discrete_sequence=CHART_COLORS,
            labels={"x": "Date", "value": "Price (USD)", "variable": "Indicator"},
            title="Closing Price vs 20-Day and 50-Day Moving Averages"
        )
        sma_fig.update_layout(template="plotly_white", height=450, hovermode="x unified", title_font=dict(color=PURPLE, size=20))
        st.plotly_chart(sma_fig, use_container_width=True)

    st.subheader("Daily Returns Analysis")

    if not filtered_df.empty:
        returns_fig = px.bar(
            filtered_df,
            x=filtered_df.index,
            y="Daily Return (%)",
            title="Daily Stock Returns",
            labels={"x": "Date", "Daily Return (%)": "Return (%)"},
            color="Daily Return (%)",
            color_continuous_scale=["red", "yellow", "green"]
        )
        returns_fig.update_layout(template="plotly_white", height=400, title_font=dict(color=PURPLE, size=20))
        st.plotly_chart(returns_fig, use_container_width=True)

    st.subheader("Volatility Analysis")

    if not filtered_df.empty:
        volatility_fig = px.line(
            filtered_df,
            x=filtered_df.index,
            y="Volatility (20-day)",
            title="20-Day Rolling Volatility",
            labels={"x": "Date", "Volatility (20-day)": "Volatility (%)"}
        )
        volatility_fig.update_traces(line=dict(color=RED, width=3))
        volatility_fig.update_layout(template="plotly_white", height=400, title_font=dict(color=PURPLE, size=20))
        st.plotly_chart(volatility_fig, use_container_width=True)

    st.divider()
    st.subheader("🤖 Machine Learning Stock Price Prediction")
    st.write("Predict the next trading day's closing price using Linear Regression.")

    with st.spinner("Training the machine learning model..."):
        prediction_data, prediction_error = predict_stock_price(df)

    if prediction_error:
        st.warning(prediction_error)
    else:
        prediction = prediction_data["prediction"]
        mae = prediction_data["mae"]
        r2 = prediction_data["r2"]

        col1, col2, col3 = st.columns(3)
        col1.metric("Latest Actual Close", f"${latest_close:,.2f}")
        col2.metric("Predicted Next Close", f"${prediction:,.2f}")
        col3.metric("Mean Absolute Error", f"${mae:,.2f}")

        if r2 is not None:
            st.metric("Model R² Score", f"{r2:.3f}")

        st.subheader("Actual vs Predicted Prices")

        prediction_fig = px.line(
            prediction_data["results"],
            x=prediction_data["results"].index,
            y=["Actual Price", "Predicted Price"],
            color_discrete_sequence=[BLUE, RED],
            labels={"x": "Date", "value": "Price (USD)", "variable": "Price Type"},
            title="Model Testing: Actual vs Predicted Closing Prices"
        )
        prediction_fig.update_layout(template="plotly_white", height=450, hovermode="x unified", title_font=dict(color=PURPLE, size=20))
        st.plotly_chart(prediction_fig, use_container_width=True)

        st.caption("The model uses the previous five trading days' closing prices. Evaluation is based on a chronological test dataset. MAE measures average prediction error; R² measures how well the model explains variation in the test data.")
        st.warning("This is an educational prediction, not a reliable forecast or investment recommendation.")

    st.subheader("Historical Stock Data")
    display_df = filtered_df.sort_index(ascending=False)
    st.dataframe(display_df, use_container_width=True)

    csv = display_df.to_csv().encode("utf-8")
    st.download_button("⬇️ Download Stock Data as CSV", data=csv, file_name=f"{symbol}_stock_data.csv", mime="text/csv")

st.divider()
st.subheader("🏢 Company Comparison")
st.write("Compare the historical closing prices of two companies.")

compare_col1, compare_col2 = st.columns(2)
with compare_col1:
    company1 = st.text_input("First Company Symbol", value="AAPL").strip().upper()
with compare_col2:
    company2 = st.text_input("Second Company Symbol", value="MSFT").strip().upper()

if st.button("Compare Companies", use_container_width=True):
    if not api_key:
        st.error("Please enter your Alpha Vantage API key.")
    elif not company1 or not company2:
        st.error("Please enter both company symbols.")
    elif company1 == company2:
        st.error("Please enter two different company symbols.")
    else:
        with st.spinner("Comparing company stock prices..."):
            data1, error1 = fetch_stock_data(company1, api_key)
            if error1:
                st.error(f"{company1}: {error1}")
            else:
                data2, error2 = fetch_stock_data(company2, api_key)
                if error2:
                    st.error(f"{company2}: {error2}")
                else:
                    comparison = pd.DataFrame({
                        company1: data1["Close"],
                        company2: data2["Close"]
                    }).dropna()
                    st.session_state.comparison_data = comparison
                    st.success("Company comparison completed!")

if st.session_state.comparison_data is not None:
    comparison = st.session_state.comparison_data

    if not comparison.empty:
        st.subheader("Closing Price Comparison")
        comparison_fig = px.line(
            comparison,
            x=comparison.index,
            y=comparison.columns,
            color_discrete_sequence=CHART_COLORS,
            labels={"x": "Date", "value": "Closing Price (USD)", "variable": "Company"}
        )
        comparison_fig.update_layout(template="plotly_white", height=450, hovermode="x unified", title_font=dict(color=PURPLE, size=20))
        st.plotly_chart(comparison_fig, use_container_width=True)

        st.subheader("Comparison Data")
        st.dataframe(comparison.sort_index(ascending=False), use_container_width=True)

        comparison_csv = comparison.to_csv().encode("utf-8")
        st.download_button("⬇️ Download Comparison CSV", data=comparison_csv, file_name="company_comparison.csv", mime="text/csv")
    else:
        st.warning("No overlapping dates were found for these companies.")

st.divider()
st.caption("Stock Market Tracker | Built using Python, Streamlit, Pandas, Plotly, Scikit-learn and Alpha Vantage API.")
st.caption("Disclaimer: This dashboard is for educational purposes only. It does not provide financial advice.")
