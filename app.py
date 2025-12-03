from flask import Flask, render_template, request
import joblib
import numpy as np
import os

app = Flask(__name__)

# Load model and encoders
model = joblib.load("model/Decision_Tree.pkl")
label_encoder_gender = joblib.load("model/label_encoder_gender.pkl")
label_encoder_obesity = joblib.load("model/label_encoder_obesity.pkl")

@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        try:
            # Get form inputs
            age = int(request.form["age"])
            gender = request.form["gender"]
            height = float(request.form["height"])
            weight = float(request.form["weight"])
            bmi = float(request.form["bmi"])
            physical_activity = int(request.form["physicalActivity"])

            # Encode gender
            gender_encoded = label_encoder_gender.transform([gender])[0]

            # Prepare input data
            input_data = np.array([[age, gender_encoded, height, weight, bmi, physical_activity]])

            # Make prediction
            prediction = model.predict(input_data)
            predicted_category = label_encoder_obesity.inverse_transform(prediction)[0]

            return render_template("result.html", category=predicted_category)
        except Exception as e:
            return render_template("result.html", error=str(e))

    return render_template("index.html")


@app.route("/graphs")
def graphs():
    graphs_folder = "static/graphs"
    graph_files = [f for f in os.listdir(graphs_folder) if f.endswith((".png", ".jpg", ".jpeg"))]
    return render_template("graphs.html", graphs=graph_files)


if __name__ == "__main__":
    app.run(debug=True)
