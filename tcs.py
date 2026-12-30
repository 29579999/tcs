import streamlit as st
import pandas as pd
from prophet import Prophet
from prophet.plot import plot_components_plotly

st.set_page_config(page_title="Time Series Forecasting", layout="wide")
st.title("Time Series Forecasting Demonstration")

# 1. Define Sample Data
data = {
    'ds': ['2022-03-31', '2022-06-30', '2022-09-30', '2022-12-31', 
           '2023-03-31', '2023-06-30', '2023-09-30', '2023-12-31',
           '2024-03-31', '2024-06-30', '2024-09-30', '2024-12-31'],
    'y': [50591, 52758, 55309, 58229, 
          59162, 59381, 59692, 60584,
          61237, 62613, 64259, 65000]
}
df = pd.DataFrame(data)
df['ds'] = pd.to_datetime(df['ds'])

# ==========================================
# SIDEBAR FILTERS
# ==========================================
st.sidebar.header("1. Data Filters")

# Date Range Filter
min_date = df['ds'].min().date()
max_date = df['ds'].max().date()
selected_dates = st.sidebar.date_input(
    "Training Date Range",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date
)

# Value (y) Range Filter
min_y, max_y = int(df['y'].min()), int(df['y'].max())
y_range = st.sidebar.slider(
    "Filter Target Value (y) Range",
    min_value=min_y,
    max_value=max_y,
    value=(min_y, max_y)
)

# Outlier Removal Option
exclude_outliers = st.sidebar.checkbox("Exclude Outliers (outside 1.5x IQR)", value=False)

st.sidebar.header("2. Forecast Settings")

# Forecast Horizon & Frequency
periods = st.sidebar.slider("Forecast Periods (Future Steps)", min_value=1, max_value=12, value=4)
freq_map = {"Quarter End (QE)": "QE", "Month End (ME)": "ME", "Year End (YE)": "YE", "Day (D)": "D"}
freq_label = st.sidebar.selectbox("Forecast Frequency", list(freq_map.keys()), index=0)
freq = freq_map[freq_label]

# Confidence Interval
interval_width = st.sidebar.slider(
    "Uncertainty Interval Width",
    min_value=0.50,
    max_value=0.99,
    value=0.80,
    step=0.05
)

st.sidebar.header("3. Model Hyperparameters")

# Growth & Seasonality
growth_type = st.sidebar.selectbox("Growth Model", ["linear", "flat"])
seasonality_mode = st.sidebar.selectbox("Seasonality Mode", ["additive", "multiplicative"])

yearly_seasonality = st.sidebar.selectbox("Yearly Seasonality", ["auto", True, False])
quarterly_seasonality = st.sidebar.checkbox("Add Custom Quarterly Seasonality", value=False)

changepoint_prior_scale = st.sidebar.slider(
    "Changepoint Prior Scale (Trend Flexibility)",
    min_value=0.001,
    max_value=0.5,
    value=0.05,
    step=0.005,
    format="%.3f"
)

seasonality_prior_scale = st.sidebar.slider(
    "Seasonality Prior Scale",
    min_value=0.01,
    max_value=10.0,
    value=10.0,
    step=0.1
)

st.sidebar.header("4. Display Options")
show_history = st.sidebar.checkbox("Include Historical Data in Forecast Table", value=False)
show_components = st.sidebar.checkbox("Show Forecast Components Plot", value=True)
round_decimals = st.sidebar.number_input("Decimal Places in Table", min_value=0, max_value=4, value=2)

# ==========================================
# APPLY DATA FILTERS
# ==========================================
filtered_df = df.copy()

# Apply Date Filter (handle single date selection safely while user is clicking)
if len(selected_dates) == 2:
    start_date, end_date = selected_dates
    filtered_df = filtered_df[
        (filtered_df['ds'].dt.date >= start_date) & 
        (filtered_df['ds'].dt.date <= end_date)
    ]

# Apply Value Range Filter
filtered_df = filtered_df[
    (filtered_df['y'] >= y_range[0]) & 
    (filtered_df['y'] <= y_range[1])
]

# Apply IQR Outlier Filter
if exclude_outliers and len(filtered_df) > 4:
    Q1 = filtered_df['y'].quantile(0.25)
    Q3 = filtered_df['y'].quantile(0.75)
    IQR = Q3 - Q1
    filtered_df = filtered_df[
        (filtered_df['y'] >= Q1 - 1.5 * IQR) & 
        (filtered_df['y'] <= Q3 + 1.5 * IQR)
    ]

# Guardrail: Prophet requires at least 2 rows to fit
if len(filtered_df) < 2:
    st.error("Not enough data points after filtering. Please widen your date or value filters (minimum 2 rows required).")
    st.stop()

# Display Input Data & Metrics
col1, col2, col3 = st.columns(3)
col1.metric("Rows Used for Training", len(filtered_df))
col2.metric("Min Value (y)", f"{filtered_df['y'].min():,.0f}")
col3.metric("Max Value (y)", f"{filtered_df['y'].max():,.0f}")

st.write("### Filtered Input Data")
st.dataframe(filtered_df, use_container_width=True)

# ==========================================
# 2. TRAIN MODEL
# ==========================================
model = Prophet(
    growth=growth_type,
    seasonality_mode=seasonality_mode,
    yearly_seasonality=yearly_seasonality,
    changepoint_prior_scale=changepoint_prior_scale,
    seasonality_prior_scale=seasonality_prior_scale,
    interval_width=interval_width
)

if quarterly_seasonality:
    model.add_seasonality(name='quarterly', period=91.25, fourier_order=5)

model.fit(filtered_df)

# ==========================================
# 3. MAKE FORECAST
# ==========================================
future = model.make_future_dataframe(periods=periods, freq=freq)
forecast = model.predict(future)

# ==========================================
# 4. DISPLAY RESULTS
# ==========================================
st.write("### Forecast Results")

display_cols = ['ds', 'yhat', 'yhat_lower', 'yhat_upper', 'trend']
result_df = forecast[display_cols].copy()

if not show_history:
    result_df = result_df.tail(periods)

# Round numeric columns
for col in ['yhat', 'yhat_lower', 'yhat_upper', 'trend']:
    result_df[col] = result_df[col].round(round_decimals)

st.dataframe(result_df, use_container_width=True)

# Download filtered forecast as CSV
csv = result_df.to_csv(index=False).encode('utf-8')
st.download_button(
    label="Download Forecast as CSV",
    data=csv,
    file_name="prophet_forecast.csv",
    mime="text/csv"
)

# Plotting
st.write("### Forecast Plot")
fig1 = model.plot(forecast)
st.pyplot(fig1)

if show_components:
    st.write("### Forecast Components")
    fig2 = model.plot_components(forecast)
    st.pyplot(fig2)