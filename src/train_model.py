import pickle
from sklearn.ensemble import RandomForestClassifier
from data_preprocessing import load_data, preprocess

df = load_data("data/fraud.csv")
X_train, X_test, y_train, y_test, scaler = preprocess(df)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# save model
with open("models/model.pkl", "wb") as f:
    pickle.dump(model, f)

# save scaler
with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Training done!")