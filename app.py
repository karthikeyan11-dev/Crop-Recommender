from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        try:
            # Get form data with defaults
            form_data = {
                'N': request.form.get('N', ''),
                'P': request.form.get('P', ''),
                'K': request.form.get('K', ''),
                'temperature': request.form.get('temperature', ''),
                'humidity': request.form.get('humidity', ''),
                'ph': request.form.get('ph', ''),
                'rainfall': request.form.get('rainfall', '')
            }
            
            # Convert to floats (use defaults if empty)
            features = [
                float(form_data['N'] or 0),
                float(form_data['P'] or 0),
                float(form_data['K'] or 0),
                float(form_data['temperature'] or 20),
                float(form_data['humidity'] or 50),
                float(form_data['ph'] or 7),
                float(form_data['rainfall'] or 100)
            ]
            
            # Load models
            scaler = joblib.load("trained_model/scaler.pkl")
            model = joblib.load("trained_model/xgboost_model.pkl")
            le = joblib.load("trained_model/label_encoder.pkl")
            
            # Predict
            scaled_features = scaler.transform([features])
            prediction = model.predict(scaled_features)
            crop = le.inverse_transform(prediction)[0]
            
            return render_template('index.html',
                                prediction=crop,
                                form_data=form_data)
            
        except Exception as e:
            return render_template('index.html',
                                error=str(e),
                                form_data=request.form)
    
    # Initial load - empty form
    return render_template('index.html', form_data={})

if __name__ == '__main__':
    app.run(debug=True)
