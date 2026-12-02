import streamlit as st
import requests
import pandas as pd
import hashlib
import os

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="RetainIQ | Customer Retention",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded"
)

# On Streamlit Community Cloud, set API_URL in App settings > Secrets.
# When running locally, the app uses the local FastAPI backend.
try:
    API_URL = st.secrets["API_URL"]
except Exception:
    API_URL = os.getenv(
        "API_URL",
        "http://127.0.0.1:8000"
    )

API_URL = API_URL.rstrip("/")


# ==========================================
# 2. API HELPER FUNCTION
# ==========================================

def api_request(method, endpoint, **kwargs):

    try:
        response = requests.request(
            method,
            f"{API_URL}{endpoint}",
            timeout=120,
            **kwargs
        )

        response.raise_for_status()

        if response.content:
            return response.json()

        return None

    except requests.exceptions.ConnectionError:
        st.error("Backend is not running. Please start FastAPI.")

    except requests.exceptions.HTTPError:
        try:
            st.error(response.json().get("detail", response.text))
        except Exception:
            st.error(response.text)

    except Exception as e:
        st.error(f"Error: {e}")

    return None


# ==========================================
# 3. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.stApp {
    background-color: #141414;
    color: #F5F5F5;
}

section[data-testid="stSidebar"] {
    background-color: #20201E;
    border-right: 1px solid #343434;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

.dashboard-subtitle {
    color: #A7A9B4;
    font-size: 16px;
    margin-top: -12px;
    margin-bottom: 25px;
}

div[data-testid="stMetric"] {
    background: linear-gradient(
        135deg,
        #202431,
        #171B25
    );
    border: 1px solid #343B4B;
    padding: 18px;
    border-radius: 13px;
    min-height: 110px;
}

div[data-testid="stMetricLabel"] {
    color: #B8C0D4;
}

div[data-testid="stMetricValue"] {
    color: #FFFFFF;
    font-weight: 700;
}

.section-heading {
    font-size: 22px;
    font-weight: 700;
    margin-top: 12px;
    margin-bottom: 16px;
}

.info-card {
    background: #1B2230;
    border: 1px solid #343B4B;
    border-radius: 12px;
    padding: 17px;
    margin-bottom: 10px;
}

.small-note {
    color: #A7A9B4;
    font-size: 12px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 4. SIDEBAR
# ==========================================

st.sidebar.title("RetainIQ")

st.sidebar.caption("Customer Retention System")

st.sidebar.divider()

page = st.sidebar.selectbox(
    "Choose a Page",
    [
        "Dashboard",
        "Predict Churn",
        "Customers",
        "Bulk Prediction",
        "Dataset Management",
        "Customer Intelligence",
        "Prediction Explanation",
        "What-if Scenario"
    ]
)

model_status = api_request(
    "GET",
    "/model/status"
)

model_trained = (
    model_status is not None
    and model_status.get("trained", False)
)

st.sidebar.divider()

if model_trained:
    st.sidebar.success("Model Active")
else:
    st.sidebar.warning("Model Not Trained")

st.sidebar.caption("RetainIQ | Customer Retention System")


# ==========================================
# 5. DASHBOARD
# ==========================================

if page == "Dashboard":

    title_col, status_col = st.columns([5, 1])

    with title_col:

        st.title("RetainIQ Dashboard")

        st.markdown(
            '<div class="dashboard-subtitle">'
            'Understand customer behaviour, monitor churn risk, '
            'and protect revenue.'
            '</div>',
            unsafe_allow_html=True
        )

    with status_col:

        if model_trained:
            st.success("Model Active")
        else:
            st.warning("Model Not Trained")

    dashboard = api_request("GET", "/dashboard")
    metrics = api_request("GET", "/metrics")

    if dashboard is None:

        st.error("Unable to load dashboard data.")

    else:

        st.markdown(
            '<div class="section-heading">Customer Overview</div>',
            unsafe_allow_html=True
        )

        total = int(dashboard.get("total", 0))
        high = int(dashboard.get("high", 0))
        medium = int(dashboard.get("medium", 0))
        low = int(dashboard.get("low", 0))

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Customers", f"{total:,}")
        c2.metric("High Risk", f"{high:,}")
        c3.metric("Medium Risk", f"{medium:,}")
        c4.metric("Low Risk", f"{low:,}")

        st.divider()

        st.markdown(
            '<div class="section-heading">Revenue Overview</div>',
            unsafe_allow_html=True
        )

        r1, r2 = st.columns(2)

        with r1:
            st.metric(
                "Total Monthly Revenue",
                f"{dashboard.get('revenue', 0):,.2f}"
            )

        with r2:
            st.metric(
                "Estimated Revenue at Risk",
                f"{dashboard.get('revenue_risk', 0):,.2f}"
            )

        st.divider()

        st.markdown(
            '<div class="section-heading">Customer Risk Distribution</div>',
            unsafe_allow_html=True
        )

        if total > 0:

            risk_items = [
                ("High Risk", high),
                ("Medium Risk", medium),
                ("Low Risk", low)
            ]

            for label, count in risk_items:

                percentage = (count / total) * 100

                left, right = st.columns([4, 1])

                with left:
                    st.markdown(f"**{label}**")

                with right:
                    st.markdown(
                        f"**{count} ({percentage:.1f}%)**"
                    )

                st.progress(percentage / 100)

        else:

            st.info(
                "No saved customers yet. Use Predict Churn "
                "to score and save a customer."
            )

        st.divider()

    st.markdown(
        '<div class="section-heading">'
        'Machine Learning Model Performance'
        '</div>',
        unsafe_allow_html=True
    )

    if not model_trained:

        st.info(
            "No trained model is available. Go to Dataset "
            "Management and train a model first."
        )

    elif metrics is not None:

        info1, info2 = st.columns(2)

        with info1:
            st.markdown("**Selected Algorithm**")
            st.info(metrics.get("model", "Not available"))

        with info2:
            st.markdown("**Training Data Source**")
            st.info(metrics.get("source", "Not available"))

        st.markdown("**Model Evaluation Scores**")

        m1, m2, m3, m4, m5 = st.columns(5)

        m1.metric("Accuracy", f"{metrics.get('accuracy', 0) * 100:.2f}%")
        m2.metric("Precision", f"{metrics.get('precision', 0) * 100:.2f}%")
        m3.metric("Recall", f"{metrics.get('recall', 0) * 100:.2f}%")
        m4.metric("F1 Score", f"{metrics.get('f1', 0) * 100:.2f}%")
        m5.metric("ROC-AUC", f"{metrics.get('roc_auc', 0) * 100:.2f}%")

        st.caption(
            "Model scores are calculated using held-out evaluation data. "
            "Customer totals and revenue come from backend dashboard data."
        )

    else:

        st.warning(
            "Model evaluation metrics could not be loaded."
        )


# ==========================================
# 6. PREDICT CHURN
# ==========================================

elif page == "Predict Churn":

    st.title("Customer Churn Prediction")

    st.write(
        "Enter customer details to predict churn probability."
    )

    if not model_trained:
        st.warning("Train a model in Dataset Management first.")

    with st.form("prediction_form"):

        name = st.text_input("Customer Name")

        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=1200,
            value=12
        )

        monthly_charges = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=80.0
        )

        contract = st.selectbox(
            "Contract",
            ["Monthly", "Annual", "Two years"]
        )

        support = st.selectbox(
            "Support Available",
            ["Yes", "No"]
        )

        submit = st.form_submit_button(
            "Predict Churn",
            disabled=not model_trained
        )

    if submit:

        customer = {
            "name": name.strip() or "New Customer",
            "tenure": tenure,
            "monthly_charges": monthly_charges,
            "contract": contract,
            "support": support
        }

        result = api_request(
            "POST",
            "/predict",
            json=customer
        )

        if result is not None:

            st.session_state["prediction_result"] = result
            st.session_state["prediction_customer"] = customer

            st.session_state.pop(
                "saved_customer_id",
                None
            )

    if (
        "prediction_result" in st.session_state
        and model_trained
    ):

        result = st.session_state["prediction_result"]

        st.divider()
        st.subheader("Prediction Result")

        probability = result["probability"]

        st.metric(
            "Churn Probability",
            f"{probability * 100:.2f}%"
        )

        st.progress(float(probability))

        st.write("Risk:", result["risk"])
        st.info(result["recommendation"])
        st.write(result["support_action"])

        # SAVE CUSTOMER

        if "saved_customer_id" not in st.session_state:

            if st.button("Save Customer"):

                saved = api_request(
                    "POST",
                    "/customers",
                    json=st.session_state["prediction_customer"]
                )

                if saved is not None:

                    st.session_state["saved_customer_id"] = saved["id"]
                    st.success("Customer saved successfully!")

        else:

            st.success(
                f"Customer already saved. ID: "
                f"{st.session_state['saved_customer_id']}"
            )

        # EXPLAIN PREDICTION

        if st.button("Explain Prediction"):

            explanation = api_request(
                "POST",
                "/explain",
                json=st.session_state["prediction_customer"]
            )

            if explanation is not None:

                st.subheader("Prediction Explanation")

                st.metric(
                    "Current Probability",
                    f"{explanation['prediction']['probability'] * 100:.2f}%"
                )

                factors = pd.DataFrame(
                    explanation["factors"]
                )

                factors["probability"] = (
                    factors["probability"] * 100
                ).round(2)

                st.dataframe(
                    factors,
                    width="stretch"
                )


# ==========================================
# 7. CUSTOMERS
# ==========================================

elif page == "Customers":

    st.title("Customer Management")

    st.write(
        "View uploaded-dataset customers and individually "
        "saved customers."
    )

    if st.button("Refresh Customers", key="refresh_customers"):
        st.rerun()

    customers = api_request("GET", "/customers")

    if customers is None:

        st.error(
            "Unable to load customers. Check FastAPI and "
            "the GET /customers endpoint."
        )

    elif not customers:

        st.info(
            "No customers found. Train a dataset or save a customer "
            "from the Predict Churn page."
        )

    else:

        df = pd.DataFrame(customers)

        if "record_type" not in df.columns:
            df["record_type"] = "Saved Customer"

        df["record_type"] = (
            df["record_type"]
            .fillna("Saved Customer")
            .astype(str)
        )

        if "name" not in df.columns:
            df["name"] = "Unnamed Customer"

        if "risk" not in df.columns:
            df["risk"] = "Unknown"

        if "probability" not in df.columns:
            df["probability"] = 0.0

        df["probability"] = pd.to_numeric(
            df["probability"],
            errors="coerce"
        ).fillna(0.0)

        # CUSTOMER SUMMARY

        total_customers = len(df)

        high_count = (
            df["risk"].astype(str).str.lower() == "high"
        ).sum()

        medium_count = (
            df["risk"].astype(str).str.lower() == "medium"
        ).sum()

        low_count = (
            df["risk"].astype(str).str.lower() == "low"
        ).sum()

        uploaded_count = (
            df["record_type"].str.lower() == "uploaded dataset"
        ).sum()

        saved_count = (
            df["record_type"].str.lower() == "saved customer"
        ).sum()

        st.subheader("Customer Overview")

        metric1, metric2, metric3, metric4, metric5 = st.columns(5)

        metric1.metric("Total Customers", f"{total_customers:,}")
        metric2.metric("High Risk", f"{high_count:,}")
        metric3.metric("Medium Risk", f"{medium_count:,}")
        metric4.metric("Low Risk", f"{low_count:,}")
        metric5.metric("Saved Customers", f"{saved_count:,}")

        st.caption(
            f"Uploaded dataset: {uploaded_count:,} | "
            f"Individually saved: {saved_count:,}"
        )

        st.divider()

        # SEARCH AND FILTERS

        st.subheader("Search and Filter Customers")

        search_col, risk_col, type_col, sort_col = st.columns(
            [2, 1, 1, 1]
        )

        with search_col:

            search_name = st.text_input(
                "Search by customer name",
                placeholder="Enter customer name...",
                key="customer_search"
            )

        with risk_col:

            selected_risk = st.selectbox(
                "Risk Level",
                ["All", "High", "Medium", "Low"],
                key="customer_risk_filter"
            )

        with type_col:

            selected_type = st.selectbox(
                "Customer Type",
                ["All", "Uploaded Dataset", "Saved Customer"],
                key="customer_type_filter"
            )

        with sort_col:

            sort_order = st.selectbox(
                "Sort by churn probability",
                ["Highest first", "Lowest first"],
                key="customer_sort_order"
            )

        filtered_df = df.copy()

        if search_name.strip():

            filtered_df = filtered_df[
                filtered_df["name"]
                .astype(str)
                .str.contains(
                    search_name.strip(),
                    case=False,
                    na=False
                )
            ]

        if selected_risk != "All":

            filtered_df = filtered_df[
                filtered_df["risk"]
                .astype(str)
                .str.lower()
                == selected_risk.lower()
            ]

        if selected_type != "All":

            filtered_df = filtered_df[
                filtered_df["record_type"] == selected_type
            ]

        filtered_df = filtered_df.sort_values(
            by="probability",
            ascending=(sort_order == "Lowest first")
        )

        st.write(
            f"Showing **{len(filtered_df):,}** of "
            f"**{total_customers:,}** customers."
        )

        if not filtered_df.empty:

            display_df = filtered_df.copy()

            display_columns = [
                "id",
                "name",
                "tenure",
                "monthly_charges",
                "contract",
                "support",
                "probability",
                "risk",
                "revenue_risk",
                "recommendation",
                "record_type"
            ]

            available_columns = [
                column
                for column in display_columns
                if column in display_df.columns
            ]

            display_df = display_df[available_columns]

            if "probability" in display_df.columns:

                display_df["probability"] = (
                    pd.to_numeric(
                        display_df["probability"],
                        errors="coerce"
                    ) * 100
                ).round(2)

                display_df = display_df.rename(
                    columns={
                        "probability": "churn_probability_%"
                    }
                )

            if "monthly_charges" in display_df.columns:

                display_df["monthly_charges"] = pd.to_numeric(
                    display_df["monthly_charges"],
                    errors="coerce"
                ).round(2)

            if "revenue_risk" in display_df.columns:

                display_df["revenue_risk"] = pd.to_numeric(
                    display_df["revenue_risk"],
                    errors="coerce"
                ).round(2)

            st.dataframe(
                display_df,
                width="stretch",
                hide_index=True
            )

            st.download_button(
                "Download Filtered Customers (CSV)",
                data=filtered_df.to_csv(index=False).encode("utf-8"),
                file_name="retainiq_customers.csv",
                mime="text/csv",
                key="download_filtered_customers"
            )

        else:

            st.info(
                "No customers match the selected search and filters."
            )

        # DELETE SAVED CUSTOMERS ONLY

        st.divider()

        st.subheader("Delete an Individually Saved Customer")

        if "id" in df.columns:

            saved_df = df[
                (df["record_type"] == "Saved Customer")
                & df["id"].notna()
            ].copy()

            saved_df["id"] = pd.to_numeric(
                saved_df["id"],
                errors="coerce"
            )

            saved_df = saved_df.dropna(subset=["id"])

            if not saved_df.empty:

                saved_df["id"] = saved_df["id"].astype(int)

                customer_options = saved_df["id"].tolist()

                customer_labels = {
                    int(row["id"]): (
                        f'{row["name"]} (ID: {int(row["id"])})'
                    )
                    for _, row in saved_df.iterrows()
                }

                selected_customer_id = st.selectbox(
                    "Select a saved customer",
                    options=customer_options,
                    format_func=lambda customer_id: customer_labels.get(
                        customer_id,
                        f"Customer ID: {customer_id}"
                    ),
                    key="delete_saved_customer"
                )

                st.warning(
                    "Uploaded dataset customers cannot be deleted here. "
                    "Only individually saved customers can be deleted."
                )

                if st.button(
                    "Delete Selected Customer",
                    key="confirm_delete_customer"
                ):

                    delete_result = api_request(
                        "DELETE",
                        f"/customers/{selected_customer_id}"
                    )

                    if delete_result is not None:

                        st.success(
                            "Saved customer deleted successfully."
                        )

                        st.rerun()

            else:

                st.info(
                    "There are no individually saved customers to delete."
                )

        else:

            st.info(
                "Customer IDs are not available, so deletion is disabled."
            )


# ==========================================
# 8. BULK PREDICTION
# ==========================================

elif page == "Bulk Prediction":

    st.title("Bulk Customer Prediction")

    st.write(
        "Upload a CSV or Excel customer file."
    )

    if not model_trained:
        st.warning("Train a model before using bulk prediction.")

    uploaded_file = st.file_uploader(
        "Choose Customer File",
        type=["csv", "xlsx"],
        key="bulk_file"
    )

    if uploaded_file is not None:

        try:

            if uploaded_file.name.lower().endswith(".csv"):
                preview = pd.read_csv(uploaded_file)
            else:
                preview = pd.read_excel(uploaded_file)

            st.subheader("Dataset Preview")

            st.dataframe(
                preview.head(10),
                width="stretch"
            )

            if st.button(
                "Predict All Customers",
                disabled=not model_trained
            ):

                result = api_request(
                    "POST",
                    "/bulk",
                    files={
                        "file": (
                            uploaded_file.name,
                            uploaded_file.getvalue()
                        )
                    }
                )

                if result is not None:

                    st.success("Bulk prediction completed!")

                    result_df = pd.DataFrame(result)

                    st.dataframe(
                        result_df,
                        width="stretch"
                    )

                    st.download_button(
                        "Download Predictions",
                        data=result_df.to_csv(index=False),
                        file_name="churn_predictions.csv",
                        mime="text/csv"
                    )

        except Exception as e:

            st.error(f"Unable to read file: {e}")


# ==========================================
# 9. DATASET MANAGEMENT
# ==========================================

elif page == "Dataset Management":

    st.title("Dataset Management")

    st.write(
        "Train the machine learning model."
    )

    st.subheader("Option 1: Use Demo Data")

    st.write(
        "Generate sample customer records automatically "
        "and train the model."
    )

    if st.button("Use Demo Data and Train Model"):

        with st.spinner("Training model using demo data..."):

            result = api_request(
                "POST",
                "/datasets/demo"
            )

        if result is not None:

            st.session_state["last_training_result"] = {
                "source": "Demo Data",
                "metrics": result.get("metrics", {})
            }

            st.success("Demo model trained successfully!")

    st.divider()

    st.subheader("Option 2: Upload Your Own Dataset")

    dataset = st.file_uploader(
        "Upload CSV or Excel Training Dataset",
        type=["csv", "xlsx"],
        key="training_dataset"
    )

    if dataset is not None:

        file_bytes = dataset.getvalue()
        dataset_hash = hashlib.sha256(file_bytes).hexdigest()

        # Automatically train only when a new file is uploaded.
        if st.session_state.get("last_trained_dataset_hash") != dataset_hash:

            file_data = {
                "file": (
                    dataset.name,
                    file_bytes
                )
            }

            with st.spinner("New dataset detected. Training machine learning model..."):

                result = api_request(
                    "POST",
                    "/datasets/train",
                    files=file_data
                )

            if result is not None:

                st.session_state["last_trained_dataset_hash"] = dataset_hash

                st.session_state["last_training_result"] = {
                    "source": "User Dataset",
                    "metrics": result.get("metrics", {}),
                    "training_rows": result.get("training_rows")
                }

                st.session_state.pop("training_preview", None)

                st.success("New dataset uploaded and model trained successfully!")

                st.write("Training Rows:", result.get("training_rows"))
                st.write("Dashboard Rows:", result.get("dashboard_rows"))

                st.info("The new model and active dashboard dataset have been updated.")

                st.rerun()

    saved = st.session_state.get("last_training_result")

    if saved is not None:

        st.subheader("Last Training Result")

        st.write("Source:", saved["source"])

        if saved.get("training_rows") is not None:

            st.write(
                "Training Rows:",
                saved["training_rows"]
            )

        st.json(saved["metrics"])


# ==========================================
# 10. CUSTOMER INTELLIGENCE
# ==========================================

elif page == "Customer Intelligence":

    st.title("Customer Intelligence")

    st.write(
        "Analyze customer segments, contracts and churn patterns."
    )

    if not model_trained:
        st.warning("Train a model before analyzing customer intelligence.")

    intelligence_file = st.file_uploader(
        "Upload Customer Dataset",
        type=["csv", "xlsx"],
        key="intelligence_file"
    )

    if intelligence_file is not None:

        if st.button(
            "Analyze Dataset",
            disabled=not model_trained
        ):

            result = api_request(
                "POST",
                "/intelligence",
                files={
                    "file": (
                        intelligence_file.name,
                        intelligence_file.getvalue()
                    )
                }
            )

            if result is not None:

                c1, c2, c3 = st.columns(3)

                c1.metric("Total Customers", result["total"])
                c2.metric("Active Customers", result["active"])

                churn_rate = result["churn_rate"]

                c3.metric(
                    "Churn Rate",
                    f"{churn_rate * 100:.2f}%"
                    if churn_rate is not None else "N/A"
                )

                st.subheader("Contract Analysis")

                st.dataframe(
                    pd.DataFrame(result["contracts"]),
                    width="stretch"
                )

                st.subheader("Customer Segments")

                st.dataframe(
                    pd.DataFrame(result["segments"]),
                    width="stretch"
                )

                st.subheader("High Priority Customers")

                st.dataframe(
                    pd.DataFrame(result["priority"]),
                    width="stretch"
                )


# ==========================================
# 11. PREDICTION EXPLANATION
# ==========================================

elif page == "Prediction Explanation":

    st.title("Prediction Explanation")

    if not model_trained:

        st.warning("Train a model first.")

    elif "prediction_customer" not in st.session_state:

        st.info(
            "First make a prediction in Predict Churn."
        )

    else:

        customer = st.session_state["prediction_customer"]

        st.subheader("Selected Customer")

        st.json(customer)

        if st.button("Analyze Prediction"):

            result = api_request(
                "POST",
                "/explain",
                json=customer
            )

            if result is not None:

                st.metric(
                    "Current Churn Probability",
                    f"{result['prediction']['probability'] * 100:.2f}%"
                )

                factors = pd.DataFrame(
                    result["factors"]
                )

                factors["probability"] = (
                    factors["probability"] * 100
                ).round(2)

                st.dataframe(
                    factors,
                    width="stretch"
                )


# ==========================================
# 12. WHAT-IF SCENARIO
# ==========================================

elif page == "What-if Scenario":

    st.title("What-if Scenario Analysis")

    if not model_trained:

        st.warning("Train a model first.")

    elif "prediction_customer" not in st.session_state:

        st.info(
            "First make a prediction in Predict Churn."
        )

    else:

        original = st.session_state["prediction_customer"]

        st.subheader("Original Customer")

        st.json(original)

        st.subheader("Modify Customer Details")

        with st.form("scenario_form"):

            modified_name = st.text_input(
                "Customer Name",
                value=original["name"]
            )

            modified_tenure = st.number_input(
                "Tenure (Months)",
                min_value=0,
                max_value=1200,
                value=int(original["tenure"])
            )

            modified_charges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                value=float(original["monthly_charges"])
            )

            modified_contract = st.selectbox(
                "Contract",
                ["Monthly", "Annual", "Two years"],
                index=["Monthly", "Annual", "Two years"].index(
                    original["contract"]
                )
            )

            modified_support = st.selectbox(
                "Support",
                ["Yes", "No"],
                index=["Yes", "No"].index(
                    original["support"]
                )
            )

            compare = st.form_submit_button(
                "Compare Scenarios"
            )

        if compare:

            modified = {
                "name": modified_name.strip() or "New Customer",
                "tenure": modified_tenure,
                "monthly_charges": modified_charges,
                "contract": modified_contract,
                "support": modified_support
            }

            result = api_request(
                "POST",
                "/scenario",
                json={
                    "original": original,
                    "modified": modified
                }
            )

            if result is not None:

                original_probability = (
                    result["original"]["probability"] * 100
                )

                modified_probability = (
                    result["modified"]["probability"] * 100
                )

                c1, c2 = st.columns(2)

                c1.metric(
                    "Original Probability",
                    f"{original_probability:.2f}%"
                )

                c2.metric(
                    "Modified Probability",
                    f"{modified_probability:.2f}%"
                )

                change = result["reduction"] * 100

                st.metric(
                    "Change in Probability",
                    f"{change:+.2f} percentage points"
                )

                if change > 0:

                    st.success(
                        "Modified scenario has lower predicted churn."
                    )

                elif change < 0:

                    st.warning(
                        "Modified scenario has higher predicted churn."
                    )

                else:

                    st.info(
                        "No change in predicted churn probability."
                    )

                comparison = pd.DataFrame([
                    {
                        "Scenario": "Original",
                        "Probability (%)": original_probability,
                        "Risk": result["original"]["risk"]
                    },
                    {
                        "Scenario": "Modified",
                        "Probability (%)": modified_probability,
                        "Risk": result["modified"]["risk"]
                    }
                ])

                st.dataframe(
                    comparison,
                    width="stretch"
                )


# ==========================================
# 13. FOOTER
# ==========================================

st.sidebar.divider()

st.sidebar.caption(
    "RetainIQ | Customer Retention System"
)