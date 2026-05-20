\
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, mean_squared_error
import joblib
import os

BASE_DIR = os.path.dirname(__file__)
perf = pd.read_csv(os.path.join(BASE_DIR, "data_performance.csv"))

# Create a pass/fail label based on final score (>=50 pass)
perf["pass_label"] = (perf["final"] >= 50).astype(int)

feature_cols = ["attendance_percent", "avg_assignment_score", "lms_activity_count", "exam1", "exam2"]
X = perf[feature_cols]
y_clf = perf["pass_label"]
y_reg = perf["final"]

# Train classification model
X_train, X_test, y_train, y_test = train_test_split(X, y_clf, test_size=0.3, random_state=42)
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)
pred = clf.predict(X_test)
print("Classification report:")
print(classification_report(y_test, pred))

# Train regression model for score prediction
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X, y_reg, test_size=0.3, random_state=42)
reg = RandomForestRegressor(n_estimators=100, random_state=42)
reg.fit(X_train_r, y_train_r)
pred_r = reg.predict(X_test_r)
print("Regression MSE:", mean_squared_error(y_test_r, pred_r))

# Save models and metadata
os.makedirs(os.path.join(BASE_DIR, "models"), exist_ok=True)
joblib.dump(clf, os.path.join(BASE_DIR, "models", "pass_clf.pkl"))
joblib.dump(reg, os.path.join(BASE_DIR, "models", "score_reg.pkl"))
print("Models saved to ./models/")
