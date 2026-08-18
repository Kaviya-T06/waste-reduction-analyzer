from flask import Flask, render_template, request
import joblib
import os

app = Flask(__name__)

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
    "saved",
    "waste_habit_model.joblib"
)

model = joblib.load(MODEL_PATH)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        features = [
            float(request.form["age"]),
            float(request.form["household_size"]),
            float(request.form["plastic_waste_kg"]),
            float(request.form["paper_waste_kg"]),
            float(request.form["food_waste_kg"]),
            float(request.form["total_waste_kg"]),
            float(request.form["recycling_frequency"]),
            float(request.form["recycling_rate"]),
            float(request.form["waste_segregation"]),
            float(request.form["reusable_products"]),
            float(request.form["composting"]),
            float(request.form["awareness_score"]),
            float(request.form["recycling_score"])
        ]

        prediction = model.predict([features])[0]

    return render_template(
        "index.html",
        prediction=prediction
    )


if __name__ == "__main__":
    app.run(debug=True)