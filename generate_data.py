import pandas as pd
import numpy as np

np.random.seed(42)
n = 2000

personalisation = np.random.randint(1, 6, n)
privacy_concern = np.random.randint(1, 6, n)
transparency = np.random.randint(1, 6, n)

# Trust increases with personalisation & transparency, drops with privacy concern
trust_score = (
    1.5
    + 0.35 * personalisation
    + 0.40 * transparency
    - 0.35 * privacy_concern
    + np.random.normal(0, 0.4, n)
).clip(1, 5).round(2)

# Behavioural response (Purchase / Engagement likelihood) driven by trust
behavioural_response = (
    0.8
    + 0.65 * trust_score
    + 0.15 * personalisation
    + np.random.normal(0, 0.3, n)
).clip(1, 5).round(2)

df = pd.DataFrame({
    "Personalisation": personalisation,
    "Privacy_Concern": privacy_concern,
    "Transparency": transparency,
    "Consumer_Trust": trust_score,
    "Behavioural_Response": behavioural_response
})

df.to_csv("survey_data.csv", index=False)
print("survey_data.csv created successfully!")