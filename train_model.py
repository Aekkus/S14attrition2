
import pandas as pd
import numpy as np
import pickle
from sklearn.linear_model import LogisticRegression

DATA_PATH = "/content/drive/MyDrive/PPA/Attrition.csv"

df = pd.read_csv(DATA_PATH)

df["Attrition"] = df["Attrition"].map({"Yes":1, "No":0})
df["Gender"] = df["Gender"].map({"Male":1, "Female":0})
df["OverTime"] = df["OverTime"].map({"Yes":1, "No":0})

categorical = [col for col in df.columns if df[col].dtype == "object"]
df = pd.get_dummies(df, columns=categorical, drop_first=True)

df.fillna(0, inplace=True)

y = df["Attrition"]
X = df.drop("Attrition", axis=1)

model = LogisticRegression(max_iter=200)
model.fit(X, y)

payload = {
    "model_type": "linear_numpy",
    "coeffs": model.coef_[0].tolist(),
    "intercept": float(model.intercept_[0]),
    "columns": X.columns.tolist()
}

with open("model.pkl", "wb") as f:
    pickle.dump(payload, f)

print("model.pkl generated successfully!")
