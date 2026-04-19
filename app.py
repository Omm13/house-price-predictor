from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

model = pickle.load(open("model/model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        features = [
        float(request.form["MedInc"]),
        float(request.form["HouseAge"]),
        float(request.form["AveRooms"]),
        float(request.form["AveBedrms"]),
        float(request.form["Population"]),
        float(request.form["AveOccup"]),
        float(request.form["Latitude"]),
        float(request.form["Longitude"])
]
        final_features = np.array(features).reshape(1, -1)
        prediction = model.predict(final_features)[0]

        prediction_usd = prediction * 100000
        prediction_k = prediction_usd / 1000

        result = f"{prediction_k:.2f}K"
        return render_template("result.html", prediction=result)

        return render_template("result.html", prediction=round(prediction, 2))
    except:
        return "Error in input"

if __name__ == "__main__":
    app.run(debug=True)