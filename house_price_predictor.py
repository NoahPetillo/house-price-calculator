import pandas as pd
import numpy as np
import altair as alt
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error

# Load & prepare main dataset

df = pd.read_csv("housing.csv").drop(["Address"], axis=1)

# Rename two important columns before everything else -- important for later calculator 
df = df.rename(columns={
    "Avg. Area House Age": "House_Age",
    "Avg. Area Number of Rooms": "Num_Rooms"
})

# Main model uses ALL features
X = df.drop("Price", axis=1)
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=42, shuffle=True, test_size=0.2
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# Print metrics to terminal (not Streamlit)
# print("MSE:", mean_squared_error(y_test, y_pred))
# print("R^2:", r2_score(y_test, y_pred))


# Feature importance chart
coefs = model.coef_
features = X.columns

coef_df = pd.DataFrame({
    "feature": features,
    "coefficient": coefs
})

feature_importance = alt.Chart(coef_df).mark_bar().encode(
    x=alt.X("coefficient:Q", title="Coefficient Value"),
    y=alt.Y("feature:N", sort='-x'),
    color=alt.Color("feature:N"),
    tooltip=["feature", "coefficient"]
).properties(
    width=600,
    height=300,
    title="Feature Importance"
)

# Correlation heatmap
corr = df.corr(numeric_only=True)

corr_long = corr.reset_index().melt(id_vars="index")
corr_long.columns = ["Feature1", "Feature2", "Correlation"]

heat_map = alt.Chart(corr_long).mark_rect().encode(
    x=alt.X("Feature1:N"),
    y=alt.Y("Feature2:N"),
    color=alt.Color("Correlation:Q", scale=alt.Scale(scheme="inferno")),
    tooltip=["Feature1", "Feature2", "Correlation"]
).properties(
    width=400,
    height=400,
    title="Feature Correlation Heatmap"
)

# Streamlit UI
st.title("🏡 House Price Predictor Dashboard")

st.subheader("Model Feature Importance")
st.altair_chart(feature_importance, use_container_width=True)
st.caption("Shows how strongly each feature influences the predicted house price.")

st.subheader("Correlation Heatmap")
st.altair_chart(heat_map, use_container_width=True)
st.caption("Shows how features relate to one another statiscally.")


# Smaller calculator model (2 features)
X_small = df[["House_Age", "Num_Rooms"]]
y_small = df["Price"]

model_calculator = LinearRegression()
model_calculator.fit(X_small, y_small)

st.subheader("🔢 Estimate a House Price Manually")

age_of_house = float(st.text_input("Enter age of house (years):", 0))
if age_of_house > 8:
    age_of_house = 8
num_rooms = float(st.text_input("Enter number of rooms:", 0))

user_input = pd.DataFrame({
    "House_Age": [age_of_house],
    "Num_Rooms": [num_rooms]
})

predicted_price = model_calculator.predict(user_input)[0]
if predicted_price < 0:
    predicted_price = 0
st.markdown("### 💰 Estimated Price:")
st.markdown(f"## **${predicted_price:,.2f}**")
