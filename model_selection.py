
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Define selected machine learning models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

print("SELECTED MACHINE LEARNING MODELS")
print("--------------------------------")

for name, model in models.items():
    print("\nModel:", name)
    print("Algorithm:", type(model).__name__)
    print("Parameters:", model.get_params())

print("\nTotal Models Selected:", len(models))
print("\nMODEL SELECTION COMPLETED!")
