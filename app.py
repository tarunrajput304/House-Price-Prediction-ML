
# ==========================================
# HOUSE PRICE PREDICTION WEB APPLICATION
# ==========================================
from datetime import datetime
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# Load trained model
MODEL_PATH = Path("models/house_price_model.joblib")

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    package = load_model()
    model = package["model"]
    features = package["features"]
    model_name = package["model_name"]

except Exception as e:
    st.error(f"Unable to load model: {e}")
    st.stop()

# Main heading
st.title("🏠 House Price Prediction System")

st.write(
    "Predict estimated median house values using "
    "Machine Learning."
)

st.caption(f"Prediction model: {model_name}")

st.divider()

# Sidebar
st.sidebar.header("About Project")

st.sidebar.write(
    """
    This project uses the California Housing Dataset
    and Machine Learning to estimate median housing values.
    """
)

st.sidebar.info(
    "Educational project. Predictions are estimates, "
    "not actual property valuations."
)

# Input section
st.subheader("Enter Housing Details")

col1, col2 = st.columns(2)

with col1:

    med_inc = st.number_input(
        "Median Income (in $10,000s)",
        min_value=0.5,
        max_value=15.0,
        value=3.87,
        step=0.1
    )

    house_age = st.number_input(
        "House Age (years)",
        min_value=1.0,
        max_value=52.0,
        value=28.0,
        step=1.0
    )

    ave_rooms = st.number_input(
        "Average Rooms",
        min_value=0.5,
        max_value=20.0,
        value=5.4,
        step=0.1
    )

    ave_bedrms = st.number_input(
        "Average Bedrooms",
        min_value=0.2,
        max_value=10.0,
        value=1.1,
        step=0.1
    )

with col2:

    population = st.number_input(
        "Population",
        min_value=1.0,
        max_value=35000.0,
        value=1400.0,
        step=100.0
    )

    ave_occup = st.number_input(
        "Average Occupancy",
        min_value=0.5,
        max_value=100.0,
        value=3.0,
        step=0.1
    )

    latitude = st.number_input(
        "Latitude",
        min_value=32.5,
        max_value=42.0,
        value=36.0,
        step=0.01,
        format="%.2f"
    )

    longitude = st.number_input(
        "Longitude",
        min_value=-124.5,
        max_value=-114.0,
        value=-119.5,
        step=0.01,
        format="%.2f"
    )

st.divider()

# Prediction button
if st.button("🔍 Predict House Price", type="primary"):

    # Create input DataFrame
    input_data = pd.DataFrame(
        [[
            med_inc,
            house_age,
            ave_rooms,
            ave_bedrms,
            population,
            ave_occup,
            latitude,
            longitude
        ]],
        columns=features
    )

    # Make prediction
    prediction = model.predict(input_data)[0]

    # Convert dataset units into USD
    predicted_price = prediction * 100000

        # Save prediction in session history
    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []

    st.session_state.prediction_history.append({
        "Date & Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
        "Model": model_name,
        "Predicted Price ($)": round(predicted_price, 2)
    })

    # Display result
    st.success("Prediction completed successfully!")

    st.subheader("Estimated House Value")

    st.metric(
        label="Predicted Median House Value",
        value=f"${predicted_price:,.2f}"
    )

    st.info(
        f"Selected Machine Learning Model: {model_name}"
    )

    st.caption(
        "This is a district-level median value estimate "
        "based on the dataset, not an individual property appraisal."
    )

st.divider()

st.subheader("Project Information")

st.write(
    """
    **Machine Learning Algorithm:** Random Forest Regressor
     
    **Dataset:** California Housing Dataset

    **Problem Type:** Regression

    **Evaluation Metric:** MAE, RMSE and R² Score
    """
)

st.caption("Developed using Python, Scikit-learn and Streamlit.")

# ---------------- MODEL PERFORMANCE DASHBOARD ----------------

st.divider()
st.title("📊 Model Performance Dashboard")

# Model comparison
st.subheader("1. Model Comparison")

comparison_paths = [
    Path("models/model_comparison.csv"),
    Path("graphs/model_comparison.csv"),
    Path("model_comparison.csv")
]

comparison_file = next(
    (path for path in comparison_paths if path.exists()),
    None
)

if comparison_file:
    comparison_df = pd.read_csv(comparison_file)
    st.dataframe(comparison_df, use_container_width=True)
else:
    st.info(
        "Model comparison CSV was not found. "
        "We will connect it after checking the training output."
    )

# Actual vs Predicted graph
st.subheader("2. Actual vs Predicted Values")

actual_graph = Path("graphs/actual_vs_predicted.png")

if actual_graph.exists():
    st.image(
        str(actual_graph),
        caption="Actual values compared with model predictions",
        use_container_width=True
    )
else:
    st.warning("Actual vs Predicted graph not found.")

# Feature importance graph
st.subheader("3. Feature Importance")

importance_graph = Path("graphs/feature_importance.png")

if importance_graph.exists():
    st.image(
        str(importance_graph),
        caption="Features influencing the Random Forest model",
        use_container_width=True
    )
else:
    st.warning("Feature importance graph not found.")

# Dataset overview
st.subheader("4. Dataset Overview")

dataset_path = Path("dataset/california_housing.csv")

if dataset_path.exists():
    dataset = pd.read_csv(dataset_path)

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", f"{len(dataset):,}")
    col2.metric("Total Features", len(dataset.columns) - 1)
    col3.metric("Missing Values", int(dataset.isnull().sum().sum()))

    with st.expander("View Dataset"):
        st.dataframe(dataset.head(10), use_container_width=True)

else:
    st.warning("Dataset file not found.")

# Model result
st.subheader("5. Best Model Result")

st.metric("Selected Model", model_name)
st.metric("Random Forest R² Score", "0.8058")

st.caption(
    "R² score measures how well the model explains variation "
    "in the target values. It is not prediction accuracy."
)

# ---------------- PREDICTION HISTORY ----------------

st.divider()
st.title("🕒 Prediction History")

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

if st.session_state.prediction_history:

    history_df = pd.DataFrame(
        st.session_state.prediction_history
    )

    st.dataframe(history_df, use_container_width=True)

    total_predictions = len(history_df)

    st.metric("Total Predictions", total_predictions)

    if st.button("Clear Prediction History"):
        st.session_state.prediction_history = []
        st.rerun()

else:
    st.info("No predictions yet. Make your first prediction above!")
