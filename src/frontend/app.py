import streamlit as st
import requests
import json
from typing import Dict, Any

# Page configuration
st.set_page_config(
    page_title="Telco Churn Prediction",
    page_icon="📞",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown(
    """
    <style>
    .main {
        padding: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #FF4B4B;
        color: white;
        font-size: 18px;
        font-weight: bold;
        padding: 0.75rem;
        border-radius: 8px;
    }
    .prediction-box {
        padding: 2rem;
        border-radius: 10px;
        margin: 1rem 0;
        text-align: center;
    }
    .churn-yes {
        background-color: #ffe6e6;
        border: 2px solid #ff4d4d;
    }
    .churn-no {
        background-color: #e6ffe6;
        border: 2px solid #4dff4d;
    }
    .risk-high {
        color: #d32f2f;
        font-weight: bold;
    }
    .risk-medium {
        color: #f57c00;
        font-weight: bold;
    }
    .risk-low {
        color: #388e3c;
        font-weight: bold;
    }
    </style>
""",
    unsafe_allow_html=True,
)

# API endpoint
API_URL = "http://localhost:8000"  # Change this to your deployed API URL


def get_prediction(customer_data: Dict[str, Any]) -> Dict[str, Any]:
    """Send prediction request to API"""
    try:
        response = requests.post(f"{API_URL}/predict", json=customer_data)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"Error connecting to API: {str(e)}")
        return None


def main():
    # Header
    st.title("📞 Telco Customer Churn Prediction")
    st.markdown("---")
    st.markdown("### Enter customer information to predict churn probability")

    # Create two columns for input fields
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📋 Personal Information")

        gender = st.selectbox(
            "Gender", options=["Male", "Female"], help="Customer's gender"
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            options=[0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No",
            help="Is the customer a senior citizen?",
        )

        partner = st.selectbox(
            "Partner", options=["Yes", "No"], help="Does the customer have a partner?"
        )

        dependents = st.selectbox(
            "Dependents",
            options=["Yes", "No"],
            help="Does the customer have dependents?",
        )

        st.subheader("📱 Phone Services")

        phone_service = st.selectbox(
            "Phone Service",
            options=["Yes", "No"],
            help="Does the customer have phone service?",
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            options=["Yes", "No", "No phone service"],
            help="Does the customer have multiple lines?",
        )

        st.subheader("🌐 Internet Services")

        internet_service = st.selectbox(
            "Internet Service",
            options=["DSL", "Fiber optic", "No"],
            help="Type of internet service",
        )

        online_security = st.selectbox(
            "Online Security",
            options=["Yes", "No", "No internet service"],
            help="Does the customer have online security?",
        )

        online_backup = st.selectbox(
            "Online Backup",
            options=["Yes", "No", "No internet service"],
            help="Does the customer have online backup?",
        )

        device_protection = st.selectbox(
            "Device Protection",
            options=["Yes", "No", "No internet service"],
            help="Does the customer have device protection?",
        )

    with col2:
        st.subheader("🛠️ Support Services")

        tech_support = st.selectbox(
            "Tech Support",
            options=["Yes", "No", "No internet service"],
            help="Does the customer have tech support?",
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            options=["Yes", "No", "No internet service"],
            help="Does the customer have streaming TV?",
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            options=["Yes", "No", "No internet service"],
            help="Does the customer have streaming movies?",
        )

        st.subheader("📄 Account Information")

        contract = st.selectbox(
            "Contract",
            options=["Month-to-month", "One year", "Two year"],
            help="Type of contract",
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            options=["Yes", "No"],
            help="Does the customer use paperless billing?",
        )

        payment_method = st.selectbox(
            "Payment Method",
            options=[
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
            help="Payment method used by the customer",
        )

        st.subheader("💰 Billing Information")

        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=100,
            value=12,
            step=1,
            help="Number of months the customer has been with the company",
        )

        monthly_charges = st.number_input(
            "Monthly Charges ($)",
            min_value=0.0,
            max_value=200.0,
            value=70.0,
            step=0.5,
            help="Monthly charge amount",
        )

        # Auto-calculate total charges
        total_charges = monthly_charges * tenure
        st.number_input(
            "Total Charges ($)",
            value=total_charges,
            disabled=True,
            help="Automatically calculated: Monthly Charges × Tenure",
        )

    # Buttons
    st.markdown("---")
    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 1])

    with col_btn2:
        predict_button = st.button("🔮 Predict Churn", use_container_width=True)

    # Prediction
    if predict_button:
        # Prepare customer data
        customer_data = {
            "gender": gender,
            "SeniorCitizen": senior_citizen,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }

        # Get prediction
        with st.spinner("Analyzing customer data..."):
            result = get_prediction(customer_data)

        if result:
            # Display results
            st.markdown("---")
            st.subheader("📊 Prediction Results")

            # Create result box
            churn_class = (
                "churn-yes" if result["churn_prediction"] == "Yes" else "churn-no"
            )
            risk_class = f"risk-{result['risk_level'].lower()}"

            st.markdown(
                f"""
                <div class="prediction-box {churn_class}">
                    <h2>Churn Prediction: <strong>{result["churn_prediction"]}</strong></h2>
                    <h3>Churn Probability: <strong>{result["churn_probability"]:.2%}</strong></h3>
                    <h3 class="{risk_class}">Risk Level: {result["risk_level"]}</h3>
                </div>
            """,
                unsafe_allow_html=True,
            )

            # Display metrics in columns
            metric_col1, metric_col2, metric_col3 = st.columns(3)

            with metric_col1:
                st.metric(
                    label="Churn Probability",
                    value=f"{result['churn_probability']:.2%}",
                )

            with metric_col2:
                st.metric(label="Risk Level", value=result["risk_level"])

            with metric_col3:
                st.metric(label="Confidence", value=f"{result['confidence']:.2%}")

    # Sidebar
    with st.sidebar:
        st.image(
            "https://via.placeholder.com/300x100/FF4B4B/FFFFFF?text=Telco", width=300
        )
        st.markdown("---")

        st.markdown("### 📖 About")
        st.info("""
        This application predicts customer churn probability using 
        machine learning. Enter customer details to get instant predictions.
        """)

        st.markdown("### 📊 Model Info")
        try:
            response = requests.get(f"{API_URL}/model-info")
            if response.status_code == 200:
                model_info = response.json()
                st.success(f"**Model:** {model_info.get('model_type', 'Unknown')}")
                st.info(f"**Features:** {model_info.get('num_features', 'N/A')}")
        except:
            st.warning("API connection unavailable")


if __name__ == "__main__":
    main()
