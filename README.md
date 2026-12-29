# Stock Market Tracker

A Python-based stock market dashboard built using Streamlit and the Alpha Vantage API. It allows users to explore stock prices, analyse historical trends, compare companies and view machine learning-based price estimates.

## Features

- Search and track stocks using their ticker symbols.
- View latest stock prices and market statistics.
- Analyse historical stock prices using interactive charts.
- Filter historical data by date range.
- Compare multiple companies.
- Calculate technical indicators such as 20-day and 50-day moving averages.
- Analyse daily returns and rolling volatility.
- Estimate the next trading day's closing price using Machine Learning.
- View model performance using MAE and R².
- Download historical and comparison data as CSV files.

## Technologies Used

- Python
- Streamlit
- Pandas
- Plotly
- Alpha Vantage API
- Scikit-learn
- Linear Regression

## Installation and Setup

1. Clone the repository:

   `git clone https://github.com/jeslynjoshitakarre/stock-market-tracker.git`

2. Navigate to the project folder:

   `cd stock-market-tracker`

3. Install the required packages:

   `pip install -r requirements.txt`

4. Run the application:

   `streamlit run app.py`

5. Enter your Alpha Vantage API key in the application.

## Machine Learning

The project uses Linear Regression to estimate the next trading day's closing price based on previous closing prices. It also evaluates model performance using Mean Absolute Error (MAE) and R².

## Note

The application uses the Alpha Vantage API. Free API accounts have request limits, so some requests may need to be spaced out.

---

Developed as a Python and Machine Learning project.
