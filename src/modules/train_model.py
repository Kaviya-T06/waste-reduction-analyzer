import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

DATA_PATH = "data/processed/waste_habits_processed.csv"
MODEL_PATH = "models/saved/waste_habit_model.joblib"
MATRIX_PATH = "results/figures/confusion_matrix.png"

df = pd.read_csv(DATA_PATH)

features = [
    "age",
    "household_size",
    "plastic_waste_kg",
    "paper_waste_kg",
    "food_waste_kg",
    "total_waste_kg",
    "recycling_frequency",
    "recycling_rate",
    "waste_segregation",
    "reusable_products",
    "composting",
    "awareness_score",
    "recycling_score"
]

target = "habit_category"

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted")
recall = recall_score(y_test, y_pred, average="weighted")
f1 = f1_score(y_test, y_pred, average="weighted")

print("Waste Reduction Analyzer - Model Evaluation")
print("---------------------------------------------")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

plt.figure(figsize=(7, 5))
plt.imshow(cm)
plt.title("Waste Habit Classification - Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.xticks(range(len(model.classes_)), model.classes_, rotation=30)
plt.yticks(range(len(model.classes_)), model.classes_)

for i in range(len(model.classes_)):
    for j in range(len(model.classes_)):
        plt.text(j, i, cm[i, j], ha="center", va="center")

plt.tight_layout()
plt.savefig(MATRIX_PATH)
plt.close()

joblib.dump(model, MODEL_PATH)

print(f"\nModel saved to: {MODEL_PATH}")
print(f"Confusion matrix saved to: {MATRIX_PATH}")