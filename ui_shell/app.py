from flask import Flask, render_template, request

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def home():
    result = None

    if request.method == "POST":
        result = {
            "category": "Moderate Waste",
            "score": 65,
            "recommendation": "Try reducing single-use plastic and increase recycling."
        }

    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)
