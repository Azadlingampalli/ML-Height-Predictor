from flask import Flask, request, render_template
import pickle
import numpy as np

app = Flask(__name__)

# Load trained model
model = pickle.load(open('model.pkl', 'rb'))
sc = pickle.load(open('sc.pkl', 'rb'))


@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    weight = float(request.form['weight'])

    scaled = sc.transform([[weight]])

    prediction = model.predict(scaled)

    return render_template(
        'index.html',
        prediction_text=f'Predicted Height: {prediction[0]:.2f}'
    )

if __name__ == "__main__":
    app.run(debug=True)
