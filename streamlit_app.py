"""Interface Streamlit pour la prédiction du churn bancaire."""

import requests
import streamlit as st

API_URL = "http://api:8000"

st.set_page_config(
    page_title="Prédiction du Churn Bancaire",
    page_icon="🏦",
    layout="centered",
)

st.title("🏦 Prédiction du départ des clients bancaires")
st.write(
    "Remplissez les informations du client pour savoir "
    "s'il risque de quitter la banque."
)

# Vérification de l'état de l'API
st.sidebar.title("État de l'API")

try:
    response = requests.get(f"{API_URL}/docs", timeout=3)
    if response.status_code == 200:
        st.sidebar.success("API connectée")
    else:
        st.sidebar.error("API indisponible")
except requests.exceptions.RequestException:
    st.sidebar.error("API non connectée")

st.divider()

# Formulaire de saisie
with st.form("customer_form"):
    st.subheader("Informations du client")

    col1, col2 = st.columns(2)

    with col1:
        credit_score = st.number_input(
            "Credit Score",
            min_value=300,
            max_value=900,
            value=650,
        )

        gender_label = st.selectbox("Gender", ["Female", "Male"])

        age = st.number_input("Age", min_value=18, max_value=100, value=35)

        tenure = st.number_input("Tenure", min_value=0, max_value=10, value=5)

        balance = st.number_input(
            "Balance",
            min_value=0.0,
            max_value=250000.0,
            value=50000.0,
        )

    with col2:
        num_products = st.number_input(
            "Number of Products",
            min_value=1,
            max_value=4,
            value=2,
        )

        has_card_label = st.selectbox("Has Credit Card?", ["Yes", "No"])

        active_label = st.selectbox("Is Active Member?", ["Yes", "No"])

        salary = st.number_input(
            "Estimated Salary",
            min_value=0.0,
            max_value=200000.0,
            value=75000.0,
        )

    submitted = st.form_submit_button(
        "🔍 Prédire",
        use_container_width=True,
    )

# Envoi des données à FastAPI
if submitted:
    customer_data = {
        "CreditScore": credit_score,
        "Gender": 0 if gender_label == "Female" else 1,
        "Age": age,
        "Tenure": tenure,
        "Balance": balance,
        "NumOfProducts": num_products,
        "HasCrCard": 1 if has_card_label == "Yes" else 0,
        "IsActiveMember": 1 if active_label == "Yes" else 0,
        "EstimatedSalary": salary,
    }

    try:
        with st.spinner("Prédiction en cours..."):
            response = requests.post(
                f"{API_URL}/predict",
                json=customer_data,
                timeout=10,
            )

        if response.status_code == 200:
            result = response.json()

            st.subheader("Résultat de la prédiction")

            if result["prediction"] == 1:
                st.warning(result["message"])
                st.metric("Prédiction", "1 - Départ probable")
            else:
                st.success(result["message"])
                st.metric("Prédiction", "0 - Client fidèle")

        elif response.status_code == 422:
            st.error(
                "Les données saisies ne respectent pas "
                "les règles de validation."
            )
            st.write(response.json())

        else:
            st.error(f"Erreur de l'API : HTTP {response.status_code}")
            st.write(response.text)

    except requests.exceptions.ConnectionError:
        st.error(
            "Impossible de contacter l'API. "
            "Vérifiez qu'elle est démarrée."
        )

    except requests.exceptions.Timeout:
        st.error("L'API met trop de temps à répondre.")

    except requests.exceptions.RequestException as error:
        st.error(f"Erreur de communication : {error}")
