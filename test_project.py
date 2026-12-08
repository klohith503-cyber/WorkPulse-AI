
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
import py_compile
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans

PROJECT_PATH = Path("/content/drive/MyDrive/AI_Employee_Productivity_System")

print("=" * 60)
print("WORKPULSE AI - PROJECT TESTING")
print("=" * 60)

# 1. Check required files
required_files = [
    "app.py",
    "requirements.txt",
    "data/employee_productivity_dataset.csv",
    "data/cleaned_employee_dataset.csv",
    "models/performance_model.pkl",
    "models/workload_kmeans_model.pkl",
    "models/preprocessing_artifacts.pkl",
    "models/trained_model_artifacts.pkl"
]

print("\n1. FILE VALIDATION")
for file in required_files:
    path = PROJECT_PATH / file
    if path.exists():
        print(f"PASS: {file}")
    else:
        print(f"FAIL: {file} is missing")

# 2. Check dataset
print("\n2. DATASET VALIDATION")
data_path = PROJECT_PATH / "data/employee_productivity_dataset.csv"
df = pd.read_csv(data_path)

print("Total employee records:", len(df))
print("Total columns:", len(df.columns))

required_columns = [
    "Employee_ID",
    "Department",
    "Tasks_Assigned",
    "Tasks_Completed",
    "Productivity_Score",
    "Workload_Score",
    "Performance_Category",
    "Workload_Category"
]

for column in required_columns:
    if column in df.columns:
        print(f"PASS: {column}")
    else:
        print(f"FAIL: Missing {column}")

print("Duplicate Employee IDs:", df["Employee_ID"].duplicated().sum())
print("Missing values:", df.isnull().sum().sum())

# 3. Load AI models
print("\n3. AI MODEL VALIDATION")

performance_model = joblib.load(
    PROJECT_PATH / "models/performance_model.pkl"
)

workload_model = joblib.load(
    PROJECT_PATH / "models/workload_kmeans_model.pkl"
)

print("Performance model:", type(performance_model).__name__)
print("Workload model:", type(workload_model).__name__)

assert isinstance(performance_model, RandomForestClassifier), \
    "Performance model is not a Random Forest classifier"

assert isinstance(workload_model, KMeans), \
    "Workload model is not a KMeans model"

print("PASS: Both AI models loaded successfully")

# 4. Test AI predictions using saved test data
print("\n4. AI PREDICTION TEST")

preprocessing = joblib.load(
    PROJECT_PATH / "models/preprocessing_artifacts.pkl"
)

def find_test_array(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if "X_test_transformed" in key and value is not None:
                return value
        for value in obj.values():
            result = find_test_array(value)
            if result is not None:
                return result
    return None

X_test = find_test_array(preprocessing)

if X_test is not None:
    X_sample = X_test[:20]

    performance_predictions = performance_model.predict(X_sample)
    workload_predictions = workload_model.predict(X_sample)

    print("Performance predictions:", performance_predictions[:5])
    print("Workload cluster predictions:", workload_predictions[:5])
    print("PASS: AI prediction test completed")
else:
    print("WARNING: Could not locate X_test_transformed.")
    print("Please inspect preprocessing_artifacts.pkl keys.")

# 5. Check Streamlit app syntax
print("\n5. STREAMLIT APP VALIDATION")

app_path = PROJECT_PATH / "app.py"

try:
    py_compile.compile(str(app_path), doraise=True)
    print("PASS: app.py syntax is valid")
except Exception as error:
    print("FAIL: app.py syntax error:", error)

# 6. Final summary
print("\n" + "=" * 60)
print("PROJECT TESTING COMPLETED")
print("=" * 60)
