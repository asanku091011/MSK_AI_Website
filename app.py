import os
os.environ['TF_USE_LEGACY_KERAS'] = '1'

from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import csv
from datetime import datetime
import uuid
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

app = Flask(__name__)

MODEL_PATH = 'keras_model.h5'
LABELS_PATH = 'labels.txt'
PATIENTS_DB = 'data/patients.csv'
SCANS_DB = 'data/scans.csv'
HISTORY_DB = 'data/history.csv'

GROQ_API_KEY = os.environ.get('GROQ_API_KEY')
if GROQ_API_KEY:
    groq_client = Groq(api_key=GROQ_API_KEY)
    print("✓ Groq configured successfully!")
else:
    groq_client = None
    print("⚠ GROQ_API_KEY not found.")

def init_databases():
    os.makedirs('data', exist_ok=True)
    if not os.path.exists(PATIENTS_DB):
        with open(PATIENTS_DB, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['patient_id', 'name', 'date_of_birth', 'gender', 'email', 'phone', 'registration_date'])
    if not os.path.exists(SCANS_DB):
        with open(SCANS_DB, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['scan_id', 'patient_id', 'scan_date', 'result', 'confidence', 'notes'])
    if not os.path.exists(HISTORY_DB):
        with open(HISTORY_DB, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['history_id', 'patient_id', 'event_type', 'event_date', 'description'])

print("Initializing databases...")
init_databases()
print("✓ Databases initialized!")

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)
print("✓ Model loaded successfully!")

with open(LABELS_PATH, 'r') as f:
    labels = [line.strip().split(' ', 1)[1] for line in f.readlines()]
print(f"✓ Labels loaded: {labels}")


def calculate_age(dob_str):
    try:
        dob = datetime.strptime(dob_str, '%Y-%m-%d')
        today = datetime.today()
        return today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
    except Exception:
        return 'Unknown'


def generate_clinical_interpretation(patient, scan_result, confidence, previous_scans):
    if not groq_client:
        return None

    age = calculate_age(patient.get('date_of_birth', ''))

    if previous_scans:
        history_lines = [
            f"  - {s['scan_date']}: {s['result']} ({s['confidence']}% confidence)"
            for s in previous_scans
        ]
        history_summary = '\n'.join(history_lines)
    else:
        history_summary = 'No previous scans on record.'

    prompt = f"""You are a clinical AI assistant supporting radiologists in a breast cancer screening system.
A mammogram has just been analyzed by an AI model. Based on the information below, write a short clinical interpretation (3-5 sentences).

Patient Information:
- Name: {patient['name']}
- Age: {age}
- Gender: {patient['gender']}

Current Scan Result:
- Classification: {scan_result}
- Confidence: {confidence:.2f}%

Previous Scan History:
{history_summary}

Your interpretation should cover:
1. What the current result means clinically.
2. What the confidence level implies about the reliability of this result.
3. Any relevant patterns or changes noted from the scan history (if available).
4. End with a clear disclaimer that this AI interpretation is not a substitute for professional medical diagnosis and that a qualified radiologist or clinician should review the results.

Write in a professional but accessible clinical tone. Do not use bullet points - output a single flowing paragraph."""

    try:
        response = groq_client.chat.completions.create(
            model='llama-3.3-70b-versatile',
            messages=[{'role': 'user', 'content': prompt}]
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        print(f"Groq API error: {e}")
        return None


def predict_image(image):
    img = image.convert('RGB')
    img = img.resize((224, 224))
    img_array = np.array(img, dtype=np.float32) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    predictions = model.predict(img_array, verbose=0)
    results = []
    for i, label in enumerate(labels):
        results.append({
            'label': label,
            'confidence': float(predictions[0][i] * 100)
        })
    results.sort(key=lambda x: x['confidence'], reverse=True)
    return results


def get_patient_by_id(patient_id):
    with open(PATIENTS_DB, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['patient_id'] == patient_id:
                return row
    return None


def get_all_patients():
    patients = []
    with open(PATIENTS_DB, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            patients.append(row)
    return patients


def create_patient(name, dob, gender, email, phone):
    patient_id = str(uuid.uuid4())[:8]
    registration_date = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open(PATIENTS_DB, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([patient_id, name, dob, gender, email, phone, registration_date])
    add_history(patient_id, 'REGISTRATION', f'Patient {name} registered')
    return patient_id


def get_patient_scans(patient_id):
    scans = []
    with open(SCANS_DB, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['patient_id'] == patient_id:
                scans.append(row)
    return scans


def add_scan(patient_id, result, confidence, notes=''):
    scan_id = str(uuid.uuid4())[:8]
    scan_date = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open(SCANS_DB, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([scan_id, patient_id, scan_date, result, confidence, notes])
    add_history(patient_id, 'SCAN', f'New scan: {result} ({confidence}% confidence)')
    return scan_id


def get_patient_history(patient_id):
    history = []
    with open(HISTORY_DB, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row['patient_id'] == patient_id:
                history.append(row)
    return history


def add_history(patient_id, event_type, description):
    history_id = str(uuid.uuid4())[:8]
    event_date = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open(HISTORY_DB, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([history_id, patient_id, event_type, event_date, description])


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/patients', methods=['GET'])
def get_patients():
    return jsonify({'patients': get_all_patients()})


@app.route('/api/patient/<patient_id>', methods=['GET'])
def get_patient(patient_id):
    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({'error': 'Patient not found'}), 404
    return jsonify({
        'patient': patient,
        'scans': get_patient_scans(patient_id),
        'history': get_patient_history(patient_id)
    })


@app.route('/api/patient/create', methods=['POST'])
def create_new_patient():
    data = request.json
    for field in ['name', 'dob', 'gender', 'email', 'phone']:
        if field not in data:
            return jsonify({'error': f'Missing field: {field}'}), 400
    patient_id = create_patient(data['name'], data['dob'], data['gender'], data['email'], data['phone'])
    return jsonify({'success': True, 'patient_id': patient_id, 'message': 'Patient registered successfully'})


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    if 'patient_id' not in request.form:
        return jsonify({'error': 'No patient ID provided'}), 400

    file = request.files['file']
    patient_id = request.form['patient_id']
    notes = request.form.get('notes', '')

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    patient = get_patient_by_id(patient_id)
    if not patient:
        return jsonify({'error': 'Patient not found'}), 404

    try:
        image = Image.open(io.BytesIO(file.read()))
        predictions = predict_image(image)
        top_result = predictions[0]

        previous_scans = get_patient_scans(patient_id)
        scan_id = add_scan(patient_id, top_result['label'], round(top_result['confidence'], 2), notes)

        interpretation = generate_clinical_interpretation(
            patient, top_result['label'], top_result['confidence'], previous_scans
        )

        response_payload = {
            'predictions': predictions,
            'scan_id': scan_id,
            'message': 'Scan saved successfully'
        }
        if interpretation:
            response_payload['interpretation'] = interpretation

        return jsonify(response_payload)

    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("\n" + "="*60)
    print("🏥 Breast Cancer Detection System")
    print("="*60)
    print("\n✓ Server starting...")
    print("✓ Open your browser and go to: http://localhost:5001")
    print("\n" + "="*60 + "\n")
    app.run(debug=True, host='0.0.0.0', port=5001)