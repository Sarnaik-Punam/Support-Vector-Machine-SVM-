
from flask import Flask, render_template_string, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load trained SVM model
MODEL_PATH = os.path.join(os.path.dirname(__file__), "svm.pkl")

with open(MODEL_PATH, "rb") as file:
    model = pickle.load(file)


HTML = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SVM Loan Prediction</title>

    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
            font-family: 'Segoe UI', sans-serif;
        }

        body {
            min-height: 100vh;
            background: linear-gradient(135deg, #141e46, #493b83, #916bbf);
            padding: 35px 15px;
        }

        .container {
            max-width: 900px;
            margin: auto;
            background: white;
            border-radius: 22px;
            overflow: hidden;
            box-shadow: 0 15px 50px rgba(0,0,0,0.3);
        }

        .header {
            text-align: center;
            padding: 35px 20px;
            color: white;
            background: linear-gradient(120deg, #5036a5, #7561d8);
        }

        .header .icon {
            font-size: 45px;
            margin-bottom: 10px;
        }

        .header h1 {
            font-size: 29px;
            margin-bottom: 10px;
        }

        .header p {
            color: #e5e1ff;
            font-size: 14px;
        }

        .content {
            padding: 35px;
        }

        .section-title {
            color: #493b83;
            font-size: 19px;
            margin-bottom: 23px;
            border-left: 5px solid #7559d9;
            padding-left: 12px;
        }

        .form-grid {
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 22px;
        }

        .field label {
            display: block;
            font-weight: 600;
            color: #333;
            margin-bottom: 9px;
            font-size: 14px;
        }

        input, select {
            width: 100%;
            padding: 13px;
            border: 1px solid #dcd9e9;
            border-radius: 9px;
            outline: none;
            font-size: 14px;
            background: #faf9ff;
            transition: 0.3s;
        }

        input:focus, select:focus {
            border-color: #7056d8;
            box-shadow: 0 0 0 3px rgba(112,86,216,0.12);
        }

        .submit-btn {
            width: 100%;
            padding: 15px;
            margin-top: 30px;
            border: none;
            border-radius: 10px;
            color: white;
            font-size: 17px;
            font-weight: bold;
            cursor: pointer;
            background: linear-gradient(120deg, #5036a5, #8565e5);
            transition: 0.3s;
        }

        .submit-btn:hover {
            transform: translateY(-2px);
            box-shadow: 0 7px 20px rgba(80,54,165,0.3);
        }

        .result {
            margin-top: 25px;
            padding: 20px;
            border-radius: 12px;
            text-align: center;
        }

        .approved {
            background: #e4f8ed;
            color: #087a42;
            border: 1px solid #a8e5c1;
        }

        .rejected {
            background: #fff0f0;
            color: #c0392b;
            border: 1px solid #f3baba;
        }

        .result h2 {
            margin-bottom: 8px;
        }

        .footer {
            text-align: center;
            padding: 20px;
            background: #f7f5ff;
            color: #777;
            font-size: 12px;
        }

        @media(max-width: 600px) {
            .form-grid {
                grid-template-columns: 1fr;
            }

            .content {
                padding: 22px;
            }

            .header h1 {
                font-size: 23px;
            }
        }
    </style>
</head>

<body>

<div class="container">

    <div class="header">
        <div class="icon">🏦</div>
        <h1>SVM Loan Prediction System</h1>
        <p>Smart Loan Eligibility Prediction Using Machine Learning</p>
    </div>

    <div class="content">

        <h3 class="section-title">📋 Applicant Information</h3>

        <form action="/predict" method="POST">

            <div class="form-grid">

                <div class="field">
                    <label>Gender</label>
                    <select name="Gender" required>
                        <option value="0">Female</option>
                        <option value="1">Male</option>
                    </select>
                </div>

                <div class="field">
                    <label>Married</label>
                    <select name="Married" required>
                        <option value="0">No</option>
                        <option value="1">Yes</option>
                    </select>
                </div>

                <div class="field">
                    <label>Dependents</label>
                    <select name="Dependents" required>
                        <option value="0">0</option>
                        <option value="1">1</option>
                        <option value="2">2</option>
                        <option value="3">3+</option>
                    </select>
                </div>

                <div class="field">
                    <label>Education</label>
                    <select name="Education" required>
                        <option value="0">Graduate</option>
                        <option value="1">Not Graduate</option>
                    </select>
                </div>

                <div class="field">
                    <label>Self Employed</label>
                    <select name="Self_Employed" required>
                        <option value="0">No</option>
                        <option value="1">Yes</option>
                    </select>
                </div>

                <div class="field">
                    <label>Applicant Income</label>
                    <input type="number" name="ApplicantIncome"
                           min="0" step="any" placeholder="Enter income" required>
                </div>

                <div class="field">
                    <label>Coapplicant Income</label>
                    <input type="number" name="CoapplicantIncome"
                           min="0" step="any" value="0" required>
                </div>

                <div class="field">
                    <label>Loan Amount (in thousands)</label>
                    <input type="number" name="LoanAmount"
                           min="0" step="any" placeholder="Enter loan amount" required>
                </div>

                <div class="field">
                    <label>Loan Amount Term (in days)</label>
                    <input type="number" name="Loan_Amount_Term"
                           min="1" step="any" value="360" required>
                </div>

                <div class="field">
                    <label>Credit History</label>
                    <select name="Credit_History" required>
                        <option value="1">Good (1)</option>
                        <option value="0">Poor (0)</option>
                    </select>
                </div>

                <div class="field">
                    <label>Property Area</label>
                    <select name="Property_Area" required>
                        <option value="0">Rural</option>
                        <option value="1">Semiurban</option>
                        <option value="2">Urban</option>
                    </select>
                </div>

            </div>

            <button type="submit" class="submit-btn">
                🔍 Check Loan Eligibility
            </button>

        </form>

        {% if prediction is not none %}

        <div class="result {{ 'approved' if prediction == 'Y' else 'rejected' }}">

            {% if prediction == 'Y' %}
                <h2>✅ Loan Approved</h2>
                <p>Congratulations! Your application is predicted as eligible for loan approval.</p>
            {% else %}
                <h2>❌ Loan Not Approved</h2>
                <p>Your application is predicted as not eligible for loan approval.</p>
            {% endif %}

        </div>

        {% endif %}

    </div>

    <div class="footer">
        © 2026 SVM Loan Prediction System | Machine Learning Project
    </div>

</div>

</body>
</html>
"""


@app.route("/")
def home():
    return render_template_string(HTML, prediction=None)


@app.route("/predict", methods=["POST"])
def predict():

    try:
        # Input features in the exact model order
        features = [
            float(request.form["Gender"]),
            float(request.form["Married"]),
            float(request.form["Dependents"]),
            float(request.form["Education"]),
            float(request.form["Self_Employed"]),
            float(request.form["ApplicantIncome"]),
            float(request.form["CoapplicantIncome"]),
            float(request.form["LoanAmount"]),
            float(request.form["Loan_Amount_Term"]),
            float(request.form["Credit_History"]),
            float(request.form["Property_Area"])
        ]

        # Model prediction
        input_data = np.array(features).reshape(1, -1)

        result = model.predict(input_data)[0]

        return render_template_string(
            HTML,
            prediction=str(result)
        )

    except Exception as e:
        return f"Prediction Error: {str(e)}", 400


if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
