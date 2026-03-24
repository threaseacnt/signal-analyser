"""
Celestial Signal Analyzer PRO — Flask Backend (Phase 5)
Provides REST API + WebSocket endpoints for server-side signal processing.

Features:
  - /api/fft         POST: Server-side FFT (scipy) with custom windowing
  - /api/octave      POST: Octave band analysis (1/1 and 1/3)
  - /api/filters     POST: Apply IIR/FIR bandpass filter to signal
  - /ws              WebSocket: Stream processed FFT results to client

Install:
  pip install flask flask-socketio flask-cors scipy numpy
Run:
  python app.py
"""

from flask import Flask, request, jsonify
from flask_socketio import SocketIO, emit
from flask_cors import CORS
import numpy as np
from scipy import signal as sp_signal
from scipy.fft import fft, fftfreq
import json, base64

app = Flask(__name__)
app.config["SECRET_KEY"] = "celestial-pro-secret"
CORS(app)
socketio = SocketIO(app, cors_allowed_origins="*")

# ── Window Functions ─────────────────────────────────────
WINDOWS = {
    "rectangular":    lambda n: np.ones(n),
    "hanning":        np.hanning,
    "hamming":        np.hamming,
    "blackman":       np.blackman,
    "blackman-harris": lambda n: sp_signal.windows.blackmanharris(n),
    "flattop":        lambda n: sp_signal.windows.flattop(n),
}

# ── REST: FFT Endpoint ───────────────────────────────────
@app.route("/api/fft", methods=["POST"])
def api_fft():
    """
    Input JSON: { "samples": [...], "sample_rate": 44100, "window": "hanning" }
    Output JSON: { "frequencies": [...], "magnitude_db": [...], "peak_hz": float, "rms_dbfs": float }
    """
    data = request.json
    samples    = np.array(data["samples"], dtype=np.float32)
    sample_rate= int(data.get("sample_rate", 44100))
    win_type   = data.get("window", "hanning")

    n   = len(samples)
    win = WINDOWS.get(win_type, np.hanning)(n)
    windowed = samples * win

    spectrum = fft(windowed)[:n//2]
    mag_linear = (2.0 / n) * np.abs(spectrum)
    mag_db = 20 * np.log10(np.maximum(mag_linear, 1e-12))

    freqs = fftfreq(n, d=1.0/sample_rate)[:n//2]
    peak_idx = np.argmax(mag_linear)
    rms = float(np.sqrt(np.mean(samples**2)))
    rms_dbfs = float(20 * np.log10(max(rms, 1e-12)))

    return jsonify({
        "frequencies":  freqs.tolist(),
        "magnitude_db": mag_db.tolist(),
        "peak_hz":      float(freqs[peak_idx]),
        "peak_dbfs":    float(mag_db[peak_idx]),
        "rms_dbfs":     rms_dbfs,
        "window_used":  win_type,
        "fft_size":     n,
        "bin_width_hz": float(sample_rate / n),
    })

# ── REST: Octave Band Analysis ───────────────────────────
@app.route("/api/octave", methods=["POST"])
def api_octave():
    """
    Input JSON: { "samples": [...], "sample_rate": 44100, "mode": "1/1" }
    Output JSON: { "bands": [{ "center_hz": float, "level_db": float }] }
    """
    data = request.json
    samples     = np.array(data["samples"], dtype=np.float32)
    sample_rate = int(data.get("sample_rate", 44100))
    mode        = data.get("mode", "1/1")

    oct1  = [31.5,63,125,250,500,1000,2000,4000,8000,16000]
    oct3  = [25,31.5,40,50,63,80,100,125,160,200,250,315,400,500,630,800,
             1000,1250,1600,2000,2500,3150,4000,5000,6300,8000,10000,12500,16000,20000]
    centers = oct1 if mode == "1/1" else oct3
    factor  = 2**0.5 if mode == "1/1" else 2**(1/6)

    results = []
    for fc in centers:
        fl, fh = fc / factor, fc * factor
        sos = sp_signal.butter(4, [fl, fh], btype="bandpass", fs=sample_rate, output="sos")
        filtered = sp_signal.sosfilt(sos, samples)
        rms = float(np.sqrt(np.mean(filtered**2)))
        db  = float(20 * np.log10(max(rms, 1e-12)))
        results.append({"center_hz": fc, "level_db": db})

    return jsonify({"bands": results, "mode": mode})

# ── REST: Apply Filter ───────────────────────────────────
@app.route("/api/filters", methods=["POST"])
def api_filters():
    """
    Input JSON: { "samples": [...], "sample_rate": 44100,
                  "type": "bandpass", "low_hz": 300, "high_hz": 3400, "order": 4 }
    Output JSON: { "filtered": [...] }
    """
    data = request.json
    samples     = np.array(data["samples"], dtype=np.float32)
    sample_rate = int(data.get("sample_rate", 44100))
    ftype       = data.get("type", "bandpass")
    low         = float(data.get("low_hz", 300))
    high        = float(data.get("high_hz", 3400))
    order       = int(data.get("order", 4))

    nyq = sample_rate / 2
    if ftype == "bandpass":
        sos = sp_signal.butter(order, [low/nyq, high/nyq], btype="band", output="sos")
    elif ftype == "lowpass":
        sos = sp_signal.butter(order, high/nyq, btype="low", output="sos")
    elif ftype == "highpass":
        sos = sp_signal.butter(order, low/nyq, btype="high", output="sos")
    else:
        return jsonify({"error": "Unknown filter type"}), 400

    filtered = sp_signal.sosfilt(sos, samples)
    return jsonify({"filtered": filtered.tolist(), "filter_type": ftype})

# ── WebSocket: Real-time FFT Stream ─────────────────────
@socketio.on("audio_chunk")
def on_audio_chunk(payload):
    """
    Receive raw audio chunk from browser via WebSocket.
    Payload: { "samples": [...float], "sample_rate": int, "window": str }
    Emits:   "fft_result" with processed spectrum
    """
    samples     = np.array(payload["samples"], dtype=np.float32)
    sample_rate = int(payload.get("sample_rate", 44100))
    win_type    = payload.get("window", "hanning")

    n   = len(samples)
    win = WINDOWS.get(win_type, np.hanning)(n)
    spec = fft(samples * win)[:n//2]
    mag  = (2.0/n) * np.abs(spec)
    freqs = fftfreq(n, 1.0/sample_rate)[:n//2]

    emit("fft_result", {
        "frequencies": freqs[::4].tolist(),     # downsample for bandwidth
        "magnitude":   mag[::4].tolist(),
        "peak_hz":     float(freqs[np.argmax(mag)]),
    })

@socketio.on("connect")
def on_connect():
    emit("status", {"message": "Flask DSP backend connected", "version": "1.0"})

# ── Health Check ─────────────────────────────────────────
@app.route("/")
def index():
    return jsonify({
        "status": "online",
        "service": "Celestial Signal Analyzer PRO - DSP Backend",
        "endpoints": ["/api/fft", "/api/octave", "/api/filters"],
        "websocket": "ws://localhost:5050"
    })

@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "server": "Celestial Signal Analyzer PRO Backend"})

if __name__ == "__main__":
    print("🔭 CSA PRO Backend starting on http://localhost:5050")
    socketio.run(app, host="0.0.0.0", port=5050, debug=True)
