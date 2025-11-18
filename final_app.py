import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import plotly.express as px
import streamlit as st

# Preprocessing and modeling code
df = pd.read_csv(r"C:\Users\Ashish Srivastava\Desktop\Salvi\chhindwara_data1.csv")
df.rename(columns={'Date': 'DateTime'}, inplace=True)
df['DateTime'] = pd.to_datetime(df['DateTime'])
df_new = df.copy()
df_new['AQI_lag1'] = df_new['AQI'].shift(1)
df_new['AQI_lag2'] = df_new['AQI'].shift(2)
df_new = df_new.dropna(subset=['AQL_lag1','AQL_lag2'])
df_new['AQI_roll3'] = df_new['AQI'].rolling(window=3).mean()
df_new['AQI_roll5'] = df_new['AQI'].rolling(window=5).mean()
df_new = df_new.dropna()
df_new['month'] = df_new['DateTime'].dt.month
df_new['weekday'] = df_new['DateTime'].dt.weekday
df_new['week'] = df_new['DateTime'].dt.isocalendar().week
df_new['weekday_sin'] = np.sin(2 * np.pi * df_new['weekday'] / 7)
df_new['weekday_cos'] = np.cos(2 * np.pi * df_new['weekday'] / 7)
df_new['month_sin'] = np.sin(2 * np.pi * df_new['month'] / 12)
df_new['month_cos'] = np.cos(2 * np.pi * df_new['month'] / 12)

features = ['AQI_lag1', 'AQI_lag2', 'AQI_roll3', 'AQI_roll5', 'weekday_sin', 'weekday_cos', 'month_sin', 'month_cos']
target = 'AQI'
split_point = int(len(df_new) * 0.8)
train = df_new.iloc[:split_point]
test = df_new.iloc[split_point:]
X_train = train[features]
y_train = train[target]
X_test = test[features]
y_test = test[target]

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)

# Streamlit layout adjustments
st.set_page_config(page_title="Chhindwara Air & Environmental Dashboard", layout="centered")

st.markdown("<h1 style='text-align: center; color: #4B0082; font-size:42px; font-family: cursive;'><u>Welcome to Chhindwara City</u></h1>", unsafe_allow_html=True)
st.markdown("<h2 style='text-align: center; color: #2E4053; font-size:30px;'>🌳 Breathe Easy: Know Your Air 🌳</h2>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align: center; color: #7B3F00; font-size:22px;'>🌼 Less Air Pollution Is the Answer to a Healthy Life 🌼</h4>", unsafe_allow_html=True)
st.markdown("<h3 style='text-align: center; color: black;'>🌬️ Chhindwara Air & Environmental Quality Dashboard 🌬️</h3>", unsafe_allow_html=True)
st.markdown("<h4 style='text-align: center; color: brown;'>Insightful, interactive, and earthy — explore your local air quality trends with style</h4>", unsafe_allow_html=True)
st.markdown("<hr style='border:2px solid #8d6e63;'>", unsafe_allow_html=True)

st.header("🔬 Data Preview")
st.dataframe(df_new.style.background_gradient(cmap='YlGnBu'), height=300)

st.header("🔥 Correlation Heatmap")
corr = df_new[['AQI', 'AQI_lag1', 'AQI_lag2', 'AQI_roll3', 'AQI_roll5']].corr()
fig_corr, ax = plt.subplots(figsize=(5, 3))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", linewidths=1, square=True, ax=ax)
st.pyplot(fig_corr, use_container_width=True)

st.header("🎯 Actual vs Predicted AQI")
fig_scatter, ax = plt.subplots(figsize=(5, 3))
ax.scatter(y_test, y_pred, alpha=0.7, color='#8A2BE2')
ax.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
ax.set_xlabel('Actual AQI')
ax.set_ylabel('Predicted AQI')
ax.set_title('Actual vs Predicted AQI')
st.pyplot(fig_scatter, use_container_width=True)

st.header("📊 Interactive Plots")
st.sidebar.header("⚙️ Customize View")
columns = df_new.columns.tolist()
x_axis = st.sidebar.selectbox("Select X-axis", columns, index=0)
y_axis = st.sidebar.selectbox("Select Y-axis", columns, index=2)
chart_type = st.sidebar.radio("Chart Type", ["Scatter", "Line", "Bar", "Box", "Area"])

st.sidebar.header("🔎 Filter Data")
filter_column = st.sidebar.selectbox("Column to filter", columns, index=1)
unique_values = df_new[filter_column].dropna().unique()
selected_values = st.sidebar.multiselect("Select values", unique_values, default=unique_values)

filtered_df = df_new[df_new[filter_column].isin(selected_values)]

st.subheader(f"Visualizing {y_axis} vs {x_axis} ({chart_type} chart)")
if chart_type == "Scatter":
    fig = px.scatter(filtered_df, x=x_axis, y=y_axis, color=filter_column, title="Scatter Plot", height=450)
elif chart_type == "Line":
    fig = px.line(filtered_df, x=x_axis, y=y_axis, color=filter_column, title="Line Chart", height=450)
elif chart_type == "Bar":
    fig = px.bar(filtered_df, x=x_axis, y=y_axis, color=filter_column, title="Bar Chart", height=450)
elif chart_type == "Box":
    fig = px.box(filtered_df, x=x_axis, y=y_axis, color=filter_column, title="Box Plot", height=450)
else:
    fig = px.area(filtered_df, x=x_axis, y=y_axis, color=filter_column, title="Area Chart", height=450)

st.plotly_chart(fig, use_container_width=True)

st.write("### 📄 View Data Table")
st.dataframe(filtered_df.style.background_gradient(cmap='plasma'), height=300)

st.write("### 🤖 Model Evaluation")
st.write(f"**RMSE:** {rmse:.2f}")
st.write(f"**R² Score:** {r2:.3f}")

st.markdown("<h3 style='text-align: center; color: #2E8B57; font-family: cursive;'>“The Earth is what we all have in common. Let's keep it clean and green.” 🌎💚</h3>", unsafe_allow_html=True)

st.markdown(
    """
    <hr>
    <p style='text-align: center; color: #8d6e63; font-size:20px; font-family: cursive;'>
    Thank you for exploring! Together we can make a difference. 💫🌱
    </p>
    """, unsafe_allow_html=True
)
