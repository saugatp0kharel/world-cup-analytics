import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import joblib

# Load dataset
df = pd.read_csv("data/results.csv")

# Convert date
df["date"] = pd.to_datetime(df["date"])

# Use matches from 2014 onwards
df = df[df["date"].dt.year >= 2014]

# Create result column
def get_result(row):
    if row["home_score"] > row["away_score"]:
        return "Home Win"
    elif row["home_score"] < row["away_score"]:
        return "Away Win"
    else:
        return "Draw"

df["result"] = df.apply(get_result, axis=1)

# Encode teams
encoder = LabelEncoder()

all_teams = pd.concat([df["home_team"], df["away_team"]])
encoder.fit(all_teams)

df["home_team_encoded"] = encoder.transform(df["home_team"])
df["away_team_encoded"] = encoder.transform(df["away_team"])

# Features
X = df[[
    "home_team_encoded",
    "away_team_encoded"
]]

# Target
y = df["result"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Train model
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

# Evaluate
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)

# Save model
joblib.dump(model, "models/match_predictor.pkl")
joblib.dump(encoder, "models/team_encoder.pkl")

print("Model saved successfully!")