# AI-Driven Personalisation in Digital Marketing
**A Review of Consumer Trust, Privacy, Transparency, and Behavioural Response**

An interactive web dashboard built with **Python** and **Streamlit** to analyse how AI-powered marketing practices influence consumer trust and downstream engagement. It combines survey data analysis, Multiple Linear Regression modelling, and a live scenario simulator.

---

## Key Features

- **Overview & Trust Verdicts:** Displays average survey scores, a correlation heatmap, and automatically classifies every respondent into **Trust**, **Cautious**, or **Do Not Trust** with a donut chart breakdown.
- **Factor Impact Analysis:** Trains a Multiple Linear Regression model (`scikit-learn`) to quantify how *Personalisation*, *Privacy Concern*, and *Transparency* affect *Consumer Trust* (with $R^2$ score and OLS trendline scatter plot).
- **Live Trust & Behaviour Simulator:** Interactive sliders paired with a real-time gauge meter to simulate how changes in marketing practices shift predicted trust and behavioural response.
- **Custom Survey Support:** Upload your own Google Forms or survey `.csv` file directly from the sidebar, download a blank CSV template, or export the analysed dataset with row-level trust verdicts.
- **Insights & Research Frameworks:** Auto-generates key dataset findings alongside core theories including the *Personalisation–Privacy Paradox*, *Privacy Calculus Theory*, and *Algorithmic Transparency*.

---

## Tech Stack

- **Frontend / App Framework:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Visualisation:** Plotly
- **Statistical Modelling:** Scikit-Learn, Statsmodels

---

## Project Structure

```text
ai-marketing-trust/
├── app.py               # Main Streamlit dashboard application
├── generate_data.py     # Script to generate the 200-row sample survey dataset
├── survey_data.csv      # Default 1–5 Likert scale survey dataset
├── requirements.txt     # Python dependencies
└── .gitignore           # Excludes venv and cache files
