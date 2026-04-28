from flask import Flask, render_template, request
import numpy as np
import pandas as pd
import os
import joblib   # ✅ use joblib instead of pickle

app = Flask(__name__)

# Load the trained model
model_path = os.path.join(os.path.dirname(__file__), 'payments.pkl')

try:
    model = joblib.load(model_path)
    print("✅ Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    model = None


@app.route("/")
@app.route("/home")
def about():
    return render_template('home.html')


@app.route("/predict")
def home1():
    return render_template('predict.html')


@app.route("/pred", methods=['POST', 'GET'])
def predict():
    if request.method == 'POST':
        try:
            # Get form data
            step = float(request.form.get('step', 0))
            type_val = int(request.form.get('type_num', 0))
            amount = float(request.form.get('amount', 0))
            oldbalanceOrg = float(request.form.get('oldbalanceOrg', 0))
            newbalanceOrig = float(request.form.get('newbalanceOrig', 0))
            oldbalanceDest = float(request.form.get('oldbalanceDest', 0))
            newbalanceDest = float(request.form.get('newbalanceDest', 0))

            # Transform amount
            amount_transformed = np.log1p(np.log1p(amount))

            # Create dataframe
            feature_names = [
                'step', 'type', 'amount',
                'oldbalanceOrg', 'newbalanceOrig',
                'oldbalanceDest', 'newbalanceDest'
            ]

            features = pd.DataFrame([[
                step,
                type_val,
                amount_transformed,
                oldbalanceOrg,
                newbalanceOrig,
                oldbalanceDest,
                newbalanceDest
            ]], columns=feature_names)

            # Prediction
            if model is not None:
                prediction = model.predict(features)
                pred_val = prediction[0]

                # Handle both string and numeric outputs
                if isinstance(pred_val, str):
                    result = pred_val
                else:
                    result = "is Fraud" if pred_val == 1 else "is not Fraud"
            else:
                result = "Model not loaded correctly."

            return render_template('submit.html', prediction_text=result)

        except Exception as e:
            return render_template('submit.html', prediction_text=f"Error: {str(e)}")

    return render_template('predict.html')


if __name__ == "__main__":
    app.run(debug=True)