from flask import Flask, request, jsonify
import numpy as np
import pickle as pk

app = Flask(__name__)

model = pk.load(open('model.pk','rb'))
scaler = pk.load(open('scaler.pk','rb'))

@app.route("/")
def home():
    return jsonify({"message": "Loan Prediction Flask API Running"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # Accept name & email (not used in model but received)
        full_name = data.get("full_name")
        email = data.get("email")

        no_of_dependents = float(data["no_of_dependents"])
        education = float(data["education"])
        self_employed = float(data["self_employed"])
        income_annum = float(data["income_annum"])
        loan_amount = float(data["loan_amount"])
        loan_term = float(data["loan_term"])
        cibil_score = float(data["cibil_score"])
        assets = float(data["assets"])

        X = np.array([[
            no_of_dependents,
            education,
            self_employed,
            income_annum,
            loan_amount,
            loan_term,
            cibil_score,
            assets
        ]])

        X_scaled = scaler.transform(X)

        pred = int(model.predict(X_scaled)[0])
        prob = float(model.predict_proba(X_scaled)[0][1])

        label = "Approved" if pred == 1 else "Rejected"

        return jsonify({
            "prediction": pred,
            "label": label,
            "approval_probability": round(prob, 4),
            "received_name": full_name,
            "received_email": email
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)