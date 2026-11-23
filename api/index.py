import os, sys, random, time
from flask import Flask, render_template, jsonify, request

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
app = Flask(__name__, 
            template_folder=os.path.join(BASE_DIR, 'templates'),
            static_folder=os.path.join(BASE_DIR, 'static'))

@app.route('/')
def home():
    try:
        return render_template('index.html')
    except Exception as e:
        return f"<h1>Spectral-Aegis Online</h1><p>{e}</p>"

@app.route('/dashboard')
def dashboard():
    try:
        return render_template('dashboard.html')
    except Exception as e:
        return f"<h1>ORAN AEGIS Tier-4 Control Center</h1><p>{e}</p>"

@app.route('/api/telemetry')
def telemetry():
    channels = [433.92, 2412, 2437, 2462, 5800]
    ch = random.choice(channels)
    return jsonify({
        "status": "ACTIVE",
        "frequency_mhz": ch,
        "sample_rate_msps": 2.048,
        "latency_ms": round(random.uniform(1.2, 4.8), 2),
        "reward": round(random.uniform(8.5, 9.9), 2),
        "power_dbm": round(random.uniform(-45, -20), 1),
        "ai_engine": "NumpyDQN-Cloud",
        "timestamp": time.time()
    })

if __name__ == '__main__':
    app.run(port=5000)
