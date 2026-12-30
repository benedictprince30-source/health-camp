from pathlib import Path
import pandas as pd
df = pd.read_csv(Path(__file__).with_name('diabetes.csv'))
import pandas as pd
import numpy as np
import json
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score, roc_curve)

features = ["Glucose", "BMI", "Age", "BloodPressure"]
X = df[features].replace(0, np.nan)
y = df["Outcome"].astype(int)
assert len(df) == 768 and set(y.unique()) == {0, 1}
assert not X.duplicated().any()
print("Records by label", y.value_counts().to_dict())
print("Missing measurements", X.isna().sum().to_dict())
print(X.describe().round(1))

# SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)
model = make_pipeline(
    SimpleImputer(strategy='median'),
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42, tol=1e-8)
)
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv = cross_val_score(model, X_train, y_train, cv=folds, scoring='roc_auc')
print("Training CV mean ROC AUC", round(cv.mean(), 3))
model.fit(X_train, y_train)
print("Training rows", len(y_train), "Test rows", len(y_test))

# EVAL
scores = model.predict_proba(X_test)[:, 1]
pred = (scores >= 0.5).astype(int)
matrix = confusion_matrix(y_test, pred, labels=[0, 1])
tn, fp, fn, tp = matrix.ravel()
metrics = dict(accuracy=accuracy_score(y_test,pred), precision=precision_score(y_test,pred),
               recall=recall_score(y_test,pred), specificity=tn/(tn+fp),
               f1=f1_score(y_test,pred), auc=roc_auc_score(y_test,scores),
               baseline=(y_test==0).mean())
print("Confusion matrix (actual rows, predicted columns)")
print(matrix)
for name, value in metrics.items():
    print(name, round(value, 4))

# EXPORT
imputer, scaler, classifier = model.steps[0][1], model.steps[1][1], model.steps[2][1]
params = dict(features=features, median=imputer.statistics_.tolist(),
              mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
              weights=classifier.coef_[0].tolist(), intercept=float(classifier.intercept_[0]),
              threshold=0.5, bounds=[[float(X[c].min()), float(X[c].max())] for c in features])
# Check the portable model on every test record.
z = (imputer.transform(X_test) - params['mean']) / params['scale']
portable = 1/(1+np.exp(-(z @ params['weights'] + params['intercept'])))
np.testing.assert_allclose(portable, scores, atol=1e-12, rtol=0)
with open("glucolens_model.json", "w") as f:
    json.dump(params, f, indent=2)
print("Saved and verified the portable model.")

def predict_example(glucose, bmi, age, diastolic_bp):
    values = [glucose, bmi, age, diastolic_bp]
    for feature, value in zip(features, values):
        low, high = X[feature].min(), X[feature].max()
        if not low <= value <= high:
            raise ValueError(f"{feature} must be between {low} and {high}")
        if feature != 'BMI' and not float(value).is_integer():
            raise ValueError(f"{feature} must be a whole number")
        if feature == 'BMI' and round(value, 1) != value:
            raise ValueError("Use at most one decimal for BMI")
    sample = pd.DataFrame([values], columns=features)
    score = model.predict_proba(sample)[0, 1]
    print(f"Diabetes score {score:.1%}")
    print("Predicted positive" if score >= 0.50 else "Predicted negative")

predict_example(glucose=124, bmi=29.5, age=35, diastolic_bp=76)
