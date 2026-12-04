import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(
    page_title="AI Personalisation & Consumer Trust",
    page_icon="📊",
    layout="wide",
)

st.title("AI-Driven Personalisation in Digital Marketing")
st.caption("Interactive Review & ML Trust Detection: Privacy, Transparency, and Behavioural Response")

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

# Add Trust_Verdict and Trust_Risk_Flag to every row
df["Trust_Verdict"] = df["Consumer_Trust"].apply(classify_trust)
df["Paradox_Flag"] = df.apply(
    lambda r: "High Creepiness Risk"
    if (r["Personalisation"] >= 4 and r["Privacy_Concern"] >= 4)
    else "Normal",
    axis=1,
)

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

# Model 1: Multiple Linear Regression (Predict Trust Score)
X_trust = df[["Personalisation", "Privacy_Concern", "Transparency"]]
y_trust = df["Consumer_Trust"]
trust_model = LinearRegression()
trust_model.fit(X_trust, y_trust)
r2_score = trust_model.score(X_trust, y_trust)

# Model 2: Random Forest Classifier (Predict Trust Probability)
clf_model = RandomForestClassifier(n_estimators=100, random_state=42)
clf_model.fit(X_trust, df["Trust_Verdict"])
clf_accuracy = clf_model.score(X_trust, df["Trust_Verdict"])

# Model 3: Linear Regression (Predict Behavioural Response)
X_behav = df[["Consumer_Trust", "Personalisation"]]
y_behav = df["Behavioural_Response"]
behav_model = LinearRegression()
behav_model.fit(X_behav, y_behav)

# Navigation Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Overview & Verdicts",
    "2. Factor & Profile Analysis",
    "3. AI Trust Detector",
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
    paradox_count = (df["Paradox_Flag"] == "High Creepiness Risk").sum()

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Avg Personalisation", f"{df['Personalisation'].mean():.2f}")
    c2.metric("Avg Privacy Concern", f"{df['Privacy_Concern'].mean():.2f}")
    c3.metric("Avg Transparency", f"{df['Transparency'].mean():.2f}")
    c4.metric("Respondents Who Trust", f"{trust_pct:.1f}%")
    c5.metric("Paradox / Risk Cases", f"{paradox_count}")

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

    with st.expander("Filter & View Survey Data"):
        selected_verdicts = st.multiselect(
            "Filter by Trust Verdict:",
            options=["Trust", "Cautious", "Do Not Trust"],
            default=["Trust", "Cautious", "Do Not Trust"],
        )
        filtered_df = df[df["Trust_Verdict"].isin(selected_verdicts)]
        st.dataframe(filtered_df, use_container_width=True)

with tab2:
    st.subheader("What Drives Consumer Trust?")
    m1, m2 = st.columns(2)
    m1.info(f"Regression Fit (R² Score): **{r2_score:.2%}** of trust variation explained.")
    m2.info(f"Random Forest Classifier Accuracy: **{clf_accuracy:.2%}** on dataset.")

    col_a, col_b = st.columns(2)

    with col_a:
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
            title="Regression Impact on Trust",
        )
        fig_bar.update_traces(textposition="outside")
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_b:
        # Radar chart comparing average profiles of Trust vs Do Not Trust
        radar_df = df.groupby("Trust_Verdict")[REQUIRED_COLS].mean()
        fig_radar = go.Figure()
        for verdict in ["Trust", "Cautious", "Do Not Trust"]:
            if verdict in radar_df.index:
                vals = radar_df.loc[verdict].tolist()
                fig_radar.add_trace(go.Scatterpolar(
                    r=vals + [vals[0]],
                    theta=REQUIRED_COLS + [REQUIRED_COLS[0]],
                    fill="toself",
                    name=verdict,
                    line_color=COLOR_MAP[verdict],
                ))
        fig_radar.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 5])),
            title="Average Consumer Profile by Trust Verdict",
        )
        st.plotly_chart(fig_radar, use_container_width=True)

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
    st.subheader("AI Trust & Risk Detector")
    st.write("Adjust the sliders to predict Trust Score, ML Trust Probability, and detect privacy red flags.")

    sim_left, sim_right = st.columns([1, 1.3])

    with sim_left:
        p_val = st.slider("Personalisation Relevance", 1.0, 5.0, 4.0, 0.5)
        pr_val = st.slider("Perceived Privacy Risk", 1.0, 5.0, 2.0, 0.5)
        t_val = st.slider("Algorithmic Transparency", 1.0, 5.0, 4.0, 0.5)

        input_trust = pd.DataFrame(
            [[p_val, pr_val, t_val]],
            columns=["Personalisation", "Privacy_Concern", "Transparency"],
        )

        # Regression Prediction
        pred_trust = max(1.0, min(5.0, float(trust_model.predict(input_trust)[0])))

        # Behavioural Prediction
        input_behav = pd.DataFrame(
            [[pred_trust, p_val]],
            columns=["Consumer_Trust", "Personalisation"],
        )
        pred_behav = max(1.0, min(5.0, float(behav_model.predict(input_behav)[0])))

        # Random Forest Class Probabilities
        probs = clf_model.predict_proba(input_trust)[0]
        prob_dict = dict(zip(clf_model.classes_, probs))
        trust_prob = prob_dict.get("Trust", 0.0) * 100

        mc1, mc2 = st.columns(2)
        mc1.metric("ML Trust Probability", f"{trust_prob:.1f}%")
        mc2.metric("Behavioural Response", f"{pred_behav:.2f} / 5.00")

        if pred_trust >= 3.8:
            st.success("Verdict: **TRUST** — High Engagement & Brand Loyalty")
        elif pred_trust >= 2.5:
            st.warning("Verdict: **CAUTIOUS** — Hesitant Browsing")
        else:
            st.error("Verdict: **DO NOT TRUST** — Ad Avoidance / Opt-Out")

        # Automated Red-Flag & Recommendation Engine
        st.markdown("#### Automated Risk & Fix-It Alerts")
        alerts = []
        if p_val >= 4.0 and pr_val >= 4.0:
            alerts.append("**Paradox / Creepiness Alert:** High personalisation combined with high privacy concern makes ads feel intrusive.")
        if t_val <= 2.5:
            alerts.append("**Black-Box Alert:** Low transparency hurts credibility. Add a clear *'Why am I seeing this ad?'* notice.")
        if pr_val >= 4.0:
            alerts.append("**Data Risk Alert:** Offer a 1-click opt-out and minimise third-party data tracking to lower privacy anxiety.")

        if alerts:
            for a in alerts:
                st.warning(a)
        else:
            st.info("**Healthy Balance:** No major privacy or transparency red flags detected.")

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

        # Probability Breakdown Bar Chart
        prob_df = pd.DataFrame({
            "Verdict": list(prob_dict.keys()),
            "Probability (%)": [round(v * 100, 1) for v in prob_dict.values()],
        })
        fig_prob = px.bar(
            prob_df,
            x="Verdict",
            y="Probability (%)",
            color="Verdict",
            color_discrete_map=COLOR_MAP,
            text="Probability (%)",
            title="Random Forest Trust Probability Breakdown",
        )
        fig_prob.update_layout(yaxis_range=[0, 105], showlegend=False)
        st.plotly_chart(fig_prob, use_container_width=True)

with tab4:
    st.subheader("Auto-Generated Dataset Findings")
    strongest_pos = coef_df.loc[coef_df["Impact on Trust"].idxmax()]
    strongest_neg = coef_df.loc[coef_df["Impact on Trust"].idxmin()]

    st.markdown(f"""
    - **Strongest Trust Builder:** `{strongest_pos['Factor']}` (coefficient: **{strongest_pos['Impact on Trust']:+.3f}**)
    - **Biggest Trust Reducer:** `{strongest_neg['Factor']}` (coefficient: **{strongest_neg['Impact on Trust']:+.3f}**)
    - **Overall Trust Rate:** **{trust_pct:.1f}%** of respondents fall into the *Trust* category (score ≥ 3.8).
    - **Creepiness / Paradox Cases:** **{paradox_count}** respondents experienced high personalisation alongside high privacy concern.
    """)

    st.divider()
    st.subheader("Core Research Frameworks")
    st.markdown("""
    - **Personalisation–Privacy Paradox:** Consumers appreciate tailored recommendations, yet become uncomfortable when ads feel overly intrusive or reveal hidden data tracking.
    - **Privacy Calculus Theory:** Users weigh perceived benefits (relevance, time saved) against perceived privacy risks before deciding whether to trust a brand.
    - **Algorithmic Transparency:** Clearly explaining *why* a user sees an ad and offering simple opt-out controls reduces perceived risk and strengthens behavioural intent.
    """)