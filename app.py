import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

st.set_page_config(
    page_title="AI Personalisation & Consumer Trust",
    page_icon="📊",
    layout="wide",
)

st.title("AI-Driven Personalisation in Digital Marketing")
st.caption("Interactive Review of Consumer Trust, Privacy, Transparency, and Behavioural Response")

REQUIRED_COLS = [
    "Personalisation",
    "Privacy_Concern",
    "Transparency",
    "Consumer_Trust",
    "Behavioural_Response",
]

def classify_trust(score):
    if score >= 3.8:
        return "Trust"
    elif score >= 2.5:
        return "Cautious"
    return "Do Not Trust"

# Sidebar: Data Upload & Template
st.sidebar.header("Data Source")
uploaded_file = st.sidebar.file_uploader("Upload your survey CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    missing_cols = [col for col in REQUIRED_COLS if col not in df.columns]
    if missing_cols:
        st.error(f"Uploaded CSV is missing required columns: {', '.join(missing_cols)}")
        st.stop()
    st.sidebar.success(f"Loaded {len(df)} rows from uploaded file.")
else:
    df = pd.read_csv("survey_data.csv")
    st.sidebar.info(f"Using default sample dataset ({len(df)} rows).")

# Add Trust_Verdict column to every row
df["Trust_Verdict"] = df["Consumer_Trust"].apply(classify_trust)

# Downloadable template & analysed results
sample_csv = df[REQUIRED_COLS].head(5).to_csv(index=False).encode("utf-8")
st.sidebar.download_button(
    label="Download Blank CSV Template",
    data=sample_csv,
    file_name="survey_template.csv",
    mime="text/csv",
)

analysed_csv = df.to_csv(index=False).encode("utf-8")
st.sidebar.download_button(
    label="Download Analysed CSV (with Verdicts)",
    data=analysed_csv,
    file_name="analysed_survey_data.csv",
    mime="text/csv",
)

# Train Model 1: Predict Consumer Trust
X_trust = df[["Personalisation", "Privacy_Concern", "Transparency"]]
y_trust = df["Consumer_Trust"]
trust_model = LinearRegression()
trust_model.fit(X_trust, y_trust)
r2_score = trust_model.score(X_trust, y_trust)

# Train Model 2: Predict Behavioural Response
X_behav = df[["Consumer_Trust", "Personalisation"]]
y_behav = df["Behavioural_Response"]
behav_model = LinearRegression()
behav_model.fit(X_behav, y_behav)

# Navigation Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Overview & Verdicts",
    "2. Factor Impact Analysis",
    "3. Live Trust Simulator",
    "4. Key Insights & Theory",
])

COLOR_MAP = {
    "Trust": "#2ecc71",
    "Cautious": "#f39c12",
    "Do Not Trust": "#e74c3c",
}

with tab1:
    st.subheader("Key Survey Metrics (Scale: 1 to 5)")
    trust_pct = (df["Trust_Verdict"] == "Trust").mean() * 100

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Avg Personalisation", f"{df['Personalisation'].mean():.2f}")
    c2.metric("Avg Privacy Concern", f"{df['Privacy_Concern'].mean():.2f}")
    c3.metric("Avg Transparency", f"{df['Transparency'].mean():.2f}")
    c4.metric("Avg Consumer Trust", f"{df['Consumer_Trust'].mean():.2f}")
    c5.metric("Respondents Who Trust", f"{trust_pct:.1f}%")

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Trust Verdict Breakdown")
        verdict_counts = df["Trust_Verdict"].value_counts().reset_index()
        verdict_counts.columns = ["Verdict", "Count"]
        fig_pie = px.pie(
            verdict_counts,
            names="Verdict",
            values="Count",
            hole=0.45,
            color="Verdict",
            color_discrete_map=COLOR_MAP,
        )
        fig_pie.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_right:
        st.subheader("Correlation Heatmap")
        corr = df[REQUIRED_COLS].corr().round(2)
        fig_corr = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
        )
        st.plotly_chart(fig_corr, use_container_width=True)

    with st.expander("View Survey Data with Trust Verdicts"):
        st.dataframe(df, use_container_width=True)

with tab2:
    st.subheader("What Drives Consumer Trust?")
    st.info(f"Model Fit (R² Score): **{r2_score:.2%}** of the variation in Consumer Trust is explained by Personalisation, Privacy Concern, and Transparency.")

    coef_df = pd.DataFrame({
        "Factor": ["Personalisation", "Privacy Concern", "Transparency"],
        "Impact on Trust": trust_model.coef_.round(3),
    })
    fig_bar = px.bar(
        coef_df,
        x="Factor",
        y="Impact on Trust",
        color="Impact on Trust",
        color_continuous_scale="RdYlGn",
        text="Impact on Trust",
        title="Regression Coefficients (Positive = Builds Trust, Negative = Erodes Trust)",
    )
    fig_bar.update_traces(textposition="outside")
    st.plotly_chart(fig_bar, use_container_width=True)

    fig_scatter = px.scatter(
        df,
        x="Consumer_Trust",
        y="Behavioural_Response",
        color="Trust_Verdict",
        color_discrete_map=COLOR_MAP,
        trendline="ols",
        title="Consumer Trust vs. Behavioural Response (Engagement / Purchase Intent)",
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with tab3:
    st.subheader("Interactive Trust & Behaviour Simulator")
    st.write("Adjust the sliders to test how changes in AI marketing practices shift consumer trust and engagement.")

    sim_left, sim_right = st.columns([1, 1.3])

    with sim_left:
        p_val = st.slider("Personalisation Relevance", 1.0, 5.0, 4.0, 0.5)
        pr_val = st.slider("Perceived Privacy Risk", 1.0, 5.0, 2.0, 0.5)
        t_val = st.slider("Algorithmic Transparency", 1.0, 5.0, 4.0, 0.5)

        input_trust = pd.DataFrame(
            [[p_val, pr_val, t_val]],
            columns=["Personalisation", "Privacy_Concern", "Transparency"],
        )
        pred_trust = float(trust_model.predict(input_trust)[0])
        pred_trust = max(1.0, min(5.0, pred_trust))

        input_behav = pd.DataFrame(
            [[pred_trust, p_val]],
            columns=["Consumer_Trust", "Personalisation"],
        )
        pred_behav = float(behav_model.predict(input_behav)[0])
        pred_behav = max(1.0, min(5.0, pred_behav))

        st.metric("Predicted Behavioural Response", f"{pred_behav:.2f} / 5.00")

        if pred_trust >= 3.8:
            st.success("Verdict: **TRUST** — High Engagement & Brand Loyalty")
        elif pred_trust >= 2.5:
            st.warning("Verdict: **CAUTIOUS** — Hesitant Browsing")
        else:
            st.error("Verdict: **DO NOT TRUST** — Ad Avoidance / Opt-Out")

    with sim_right:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(pred_trust, 2),
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "Predicted Consumer Trust Score (out of 5)"},
            gauge={
                "axis": {"range": [1, 5]},
                "bar": {"color": "#1f2937"},
                "steps": [
                    {"range": [1, 2.5], "color": "#e74c3c"},
                    {"range": [2.5, 3.8], "color": "#f39c12"},
                    {"range": [3.8, 5], "color": "#2ecc71"},
                ],
            },
        ))
        st.plotly_chart(fig_gauge, use_container_width=True)

with tab4:
    st.subheader("Auto-Generated Dataset Findings")
    strongest_pos = coef_df.loc[coef_df["Impact on Trust"].idxmax()]
    strongest_neg = coef_df.loc[coef_df["Impact on Trust"].idxmin()]

    st.markdown(f"""
    - **Strongest Trust Builder:** `{strongest_pos['Factor']}` (coefficient: **{strongest_pos['Impact on Trust']:+.3f}**)
    - **Biggest Trust Reducer:** `{strongest_neg['Factor']}` (coefficient: **{strongest_neg['Impact on Trust']:+.3f}**)
    - **Overall Trust Rate:** **{trust_pct:.1f}%** of respondents fall into the *Trust* category (score ≥ 3.8).
    """)

    st.divider()
    st.subheader("Core Research Frameworks")
    st.markdown("""
    - **Personalisation–Privacy Paradox:** Consumers appreciate tailored recommendations, yet become uncomfortable when ads feel overly intrusive or reveal hidden data tracking.
    - **Privacy Calculus Theory:** Users weigh perceived benefits (relevance, time saved) against perceived privacy risks before deciding whether to trust a brand.
    - **Algorithmic Transparency:** Clearly explaining *why* a user sees an ad and offering simple opt-out controls reduces perceived risk and strengthens behavioural intent.
    """)