from flask import Flask, render_template, request, jsonify
from classifier import predict_disease, get_symptoms, get_diseases
import json

app = Flask(__name__)

@app.route('/')
def home():
    """Home page with symptom selection form"""
    symptoms = get_symptoms()
    diseases = get_diseases()
    return render_template('index.html', symptoms=symptoms, diseases=diseases)

@app.route('/about')
def about():
    """About page - now handled by JavaScript in single template"""
    symptoms = get_symptoms()
    diseases = get_diseases()
    return render_template('index.html', symptoms=symptoms, diseases=diseases)

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for disease prediction"""
    try:
        data = request.get_json()
        symptoms_dict = data.get('symptoms', {})
        
        disease, confidence = predict_disease(symptoms_dict)
        
        if disease:
            return jsonify({
                'success': True,
                'disease': disease,
                'confidence': round(confidence, 1)
            })
        else:
            return jsonify({
                'success': False,
                'message': 'Unable to make prediction'
            })
    except Exception as e:
        return jsonify({
            'success': False,
            'message': f'Error: {str(e)}'
        })

@app.route('/api/symptoms')
def api_symptoms():
    """API endpoint to get available symptoms"""
    return jsonify({
        'symptoms': get_symptoms(),
        'diseases': get_diseases()
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
