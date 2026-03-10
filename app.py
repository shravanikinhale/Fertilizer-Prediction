"""
Streamlit user interface for the Fertilizer Recommendation System.

This app:
 - Loads the trained Decision Tree model and encoders
 - Lets the user enter environmental and soil conditions
 - Predicts the best fertilizer
 - Shows model accuracy and simple visualizations
 - Displays extra tips and a prediction history table

Run with:
    streamlit run app/app.py
"""

import pandas as pd
import seaborn as sns
import streamlit as st
import matplotlib.pyplot as plt

from utils.helper_functions import (
    calculate_model_accuracy,
    get_fertilizer_tips,
    get_soil_improvement_suggestion,
    load_data,
    load_model_and_encoders,
    prepare_features_for_prediction,
)


# -----------------------------
# Streamlit page configuration
# -----------------------------
st.set_page_config(
    page_title="Fertilizer Recommendation System",
    layout="wide",
)


def inject_global_styles() -> None:
    """Inject custom CSS to adjust fonts and basic styling."""
    st.markdown(
        """
        <style>
        /* Use Times New Roman for most text, but leave generic spans/divs for icons */
        body, p, label, h1, h2, h3, h4, h5, h6, li, a, button {
            font-family: "Times New Roman", Times, serif !important;
        }

        [data-testid="stAppViewContainer"] {
            background: radial-gradient(circle at top left, #ecfdf3 0, #ffffff 40%);
        }

        .main-title {
            font-family: "Times New Roman", Times, serif;
            font-size: 3.2rem;
            font-weight: 700;
            margin-bottom: 0.25rem;
        }

        .main-subtitle {
            font-family: "Times New Roman", Times, serif;
            color: #4b5563;
            font-size: 1.05rem;
            margin-bottom: 1.5rem;
        }

        .section-title {
            font-size: 1.2rem;
            font-weight: 600;
            margin-top: 1.5rem;
            margin-bottom: 0.5rem;
        }

        .info-card {
            background: #f0fdf4;
            border-radius: 0.75rem;
            padding: 1rem 1.1rem;
            border: 1px solid #bbf7d0;
            font-size: 0.92rem;
        }

        .info-card h4 {
            margin: 0 0 0.4rem 0;
            font-size: 1rem;
            font-weight: 600;
        }

        .recommendation-card {
            background: linear-gradient(135deg, #14532d, #16a34a);
            color: #f9fafb;
            padding: 1.25rem 1.35rem;
            border-radius: 0.9rem;
            box-shadow: 0 18px 30px rgba(22, 163, 74, 0.35);
        }

        .recommendation-card h4 {
            margin: 0 0 0.5rem 0;
        }

        .recommendation-card p {
            margin: 0.15rem 0;
            font-size: 0.92rem;
        }

        .stButton > button {
            border-radius: 999px;
            padding: 0.4rem 1.5rem;
            font-weight: 600;
            border: none;
            background: linear-gradient(135deg, #22c55e, #16a34a);
            color: white;
        }

        .stButton > button:hover {
            background: linear-gradient(135deg, #16a34a, #15803d);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_model_and_encoders():
    """Load and cache the trained model and encoders."""
    return load_model_and_encoders()


@st.cache_data
def get_dataset() -> pd.DataFrame:
    """Load and cache the fertilizer dataset."""
    return load_data()


def show_prediction_page(df: pd.DataFrame, model, encoders) -> None:
    """Main page for fertilizer recommendation."""
    st.markdown(
        '<div class="section-title">Field snapshot</div>'
        "<p>Describe how your field looks today and get a fertilizer suggestion that fits those conditions.</p>",
        unsafe_allow_html=True,
    )

    soil_types = sorted(df["Soil_Type"].unique())
    crop_types = sorted(df["Crop_Type"].unique())

    left, right = st.columns([2, 1])

    with left:
        with st.container(border=True):
            st.markdown("#### Field & Weather")
            col1, col2, col3 = st.columns(3)
            with col1:
                temperature = st.number_input(
                    "Temperature (°C)",
                    min_value=10.0,
                    max_value=45.0,
                    value=26.0,
                    step=0.5,
                )
                moisture = st.number_input(
                    "Soil Moisture (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=50.0,
                    step=1.0,
                )
            with col2:
                humidity = st.number_input(
                    "Humidity (%)",
                    min_value=20.0,
                    max_value=100.0,
                    value=65.0,
                    step=1.0,
                )
                soil_type = st.selectbox("Soil Type", soil_types, index=soil_types.index("Loamy"))
            with col3:
                crop_type = st.selectbox("Crop Type", crop_types, index=crop_types.index("Wheat"))

        with st.container(border=True):
            st.markdown("#### Nutrient levels (N–P–K)")
            c1, c2, c3 = st.columns(3)
            with c1:
                nitrogen = st.number_input(
                    "Nitrogen (N)",
                    min_value=0.0,
                    max_value=150.0,
                    value=75.0,
                    step=1.0,
                )
            with c2:
                phosphorous = st.number_input(
                    "Phosphorous (P)",
                    min_value=0.0,
                    max_value=150.0,
                    value=40.0,
                    step=1.0,
                )
            with c3:
                potassium = st.number_input(
                    "Potassium (K)",
                    min_value=0.0,
                    max_value=150.0,
                    value=35.0,
                    step=1.0,
                )

    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []

    with right:
        with st.container(border=True):
            st.markdown("#### Recommendation")
            st.write("Review the summary and click the button to generate a recommendation.")

            with st.expander("Current field summary", expanded=True):
                st.write(
                    f"- Temperature: **{temperature} °C**  \n"
                    f"- Humidity: **{humidity} %**  \n"
                    f"- Moisture: **{moisture} %**  \n"
                    f"- Soil: **{soil_type}**  \n"
                    f"- Crop: **{crop_type}**  \n"
                    f"- N–P–K: **{nitrogen} / {phosphorous} / {potassium}**"
                )

            if st.button("Predict Fertilizer", use_container_width=True):
                input_features = prepare_features_for_prediction(
                    temperature=temperature,
                    humidity=humidity,
                    moisture=moisture,
                    soil_type=soil_type,
                    crop_type=crop_type,
                    nitrogen=nitrogen,
                    phosphorous=phosphorous,
                    potassium=potassium,
                    encoders=encoders,
                )

                prediction = model.predict(input_features)[0]

                st.markdown(
                    f"""
                    <div class="recommendation-card">
                        <h4>Recommended fertilizer</h4>
                        <p style="font-size: 1.05rem; font-weight: 600;">{prediction}</p>
                        <p>This choice is based on your current soil type, crop and N–P–K levels.</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("##### Usage tips")
                st.info(get_fertilizer_tips(prediction))
                st.markdown("##### Soil improvement")
                st.write(get_soil_improvement_suggestion(soil_type))

                st.session_state["prediction_history"].append(
                    {
                        "Temperature": temperature,
                        "Humidity": humidity,
                        "Moisture": moisture,
                        "Soil_Type": soil_type,
                        "Crop_Type": crop_type,
                        "Nitrogen": nitrogen,
                        "Phosphorous": phosphorous,
                        "Potassium": potassium,
                        "Recommended_Fertilizer": prediction,
                    }
                )

    st.markdown('<div class="section-title">Recent recommendations</div>', unsafe_allow_html=True)
    history = st.session_state["prediction_history"]
    if history:
        history_df = pd.DataFrame(history)
        st.dataframe(history_df, use_container_width=True, height=250)
    else:
        st.caption("No recommendations yet. Fill the form and generate one.")


def show_insights_page(df: pd.DataFrame, accuracy: float) -> None:
    """Page for dataset and model insights only."""
    st.markdown('<div class="section-title">Overview</div>', unsafe_allow_html=True)
    st.write(
        "This page gives a quick overview of how different fertilizers relate to "
        "nutrient levels and temperature in the dataset."
    )

    top1, top2 = st.columns(2)
    with top1:
        st.metric("Records in dataset", len(df))
    with top2:
        st.metric("Decision Tree accuracy", f"{accuracy * 100:.2f} %")

    st.markdown('<div class="section-title">Fertilizer distribution</div>', unsafe_allow_html=True)
    fertilizer_counts = df["Fertilizer_Name"].value_counts()
    st.bar_chart(fertilizer_counts)

    st.markdown('<div class="section-title">Average N–P–K by fertilizer</div>', unsafe_allow_html=True)
    avg_nutrients = df.groupby("Fertilizer_Name")[
        ["Nitrogen", "Phosphorous", "Potassium"]
    ].mean()
    st.bar_chart(avg_nutrients)

    st.markdown('<div class="section-title">Temperature vs fertilizer</div>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(x="Fertilizer_Name", y="Temperature", data=df, ax=ax)
    ax.set_xlabel("Fertilizer")
    ax.set_ylabel("Temperature (°C)")
    plt.xticks(rotation=45)
    st.pyplot(fig)


def main():
    inject_global_styles()
    hero_left, hero_right = st.columns([2, 1])
    with hero_left:
        st.markdown(
            '<div class="main-title">Fertilizer Recommendation System</div>'
            '<div class="main-subtitle">'
            "A simple assistant to help farmers and agronomists choose a suitable fertilizer "
            "based on real field conditions."
            "</div>",
            unsafe_allow_html=True,
        )
    with hero_right:
        st.image(
            "https://images.unsplash.com/photo-1501004318641-b39e6451bec6?auto=format&fit=crop&w=500&q=80",
            caption="Healthy green crops supported by balanced fertilizer use.",
        )

    info_left, info_right = st.columns(2)
    with info_left:
        st.markdown(
            """
            <div class="info-card">
              <h4>How to use this tool</h4>
              <ul>
                <li>Enter today's temperature, humidity and moisture.</li>
                <li>Select your soil type and crop.</li>
                <li>Adjust the N–P–K levels based on soil testing or experience.</li>
                <li>Click <strong>Predict Fertilizer</strong> to see a suggestion.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with info_right:
        st.markdown(
            """
            <div class="info-card">
              <h4>What the model considers</h4>
              <ul>
                <li>Weather: temperature and humidity.</li>
                <li>Soil moisture and soil texture.</li>
                <li>Crop nutrient demand (N–P–K).</li>
                <li>Patterns learned from past fertilizer data.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    df = get_dataset()
    model, encoders = get_model_and_encoders()
    accuracy = calculate_model_accuracy(model, encoders)

    st.sidebar.header("Navigation")
    page = st.sidebar.radio(
        "Go to",
        ["Fertilizer prediction", "Data insights"],
        index=0,
    )

    st.sidebar.header("Model summary")
    st.sidebar.metric("Decision Tree accuracy", f"{accuracy * 100:.2f} %")
    st.sidebar.write(f"Records in dataset: **{len(df)}**")

    if page == "Fertilizer prediction":
        show_prediction_page(df, model, encoders)
    else:
        show_insights_page(df, accuracy)


if __name__ == "__main__":
    main()

