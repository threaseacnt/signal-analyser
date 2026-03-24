import numpy as np
import pyaudio
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ── DSP Parameters ──
CHUNK = 2048         # FFT Size
RATE = 44100         # Sample Rate (Hz)
FORMAT = pyaudio.paFloat32
CHANNELS = 1

# ── 1. Initialize Microphone (Audio Input) ──
p = pyaudio.PyAudio()
stream = p.open(format=FORMAT, channels=CHANNELS, rate=RATE, 
                input=True, frames_per_buffer=CHUNK)

# ── 2. Setup Real-time Graphs (Matplotlib) ──
fig, (ax_osc, ax_spec) = plt.subplots(2, 1, figsize=(8, 6))
fig.canvas.manager.set_window_title('Python DSP Demo 1')
plt.style.use('dark_background')

# Oscilloscope (Time Domain)
x_time = np.arange(0, CHUNK)
line_osc, = ax_osc.plot(x_time, np.zeros(CHUNK), color='#00f2ff')
ax_osc.set_ylim(-0.5, 0.5)
ax_osc.set_title("Oscilloscope (Live Waveform)")
ax_osc.set_axis_off()

# Spectrum Analyzer (Frequency Domain)
x_freq = np.fft.rfftfreq(CHUNK, 1/RATE)
line_spec, = ax_spec.plot(x_freq, np.zeros(CHUNK//2 + 1), color='#a855f7')
ax_spec.set_xlim(0, 10000) # Show up to 10kHz
ax_spec.set_ylim(0, 50)
ax_spec.set_title("Spectrum Analyzer (FFT)")
ax_spec.set_xlabel("Frequency (Hz)")

# ── 3. The Real-time Draw Loop ──
def update_plot(frame):
    try:
        # Read raw floating-point data from mic
        data = stream.read(CHUNK, exception_on_overflow=False)
        audio_data = np.frombuffer(data, dtype=np.float32)
        
        # O-Scope Trigger Logic (Find zero-crossing)
        # Find where signal goes from negative to positive
        crossings = np.where((audio_data[:-1] < 0) & (audio_data[1:] >= 0))[0]
        if len(crossings) > 0:
            trigger_idx = crossings[0]
            # Shift data so it starts at the trigger
            audio_data = np.roll(audio_data, -trigger_idx)
            
        line_osc.set_ydata(audio_data)

        # FFT Math (Spectrum)
        window = np.hanning(CHUNK)
        spectrum = np.fft.rfft(audio_data * window)
        magnitude = np.abs(spectrum) * (2.0 / CHUNK)
        
        # Convert to Decibels for visualization
        magnitude_db = 20 * np.log10(np.maximum(magnitude, 1e-5))
        
        # We manually shift it up so it looks like bars starting from 0
        line_spec.set_ydata(magnitude_db + 100) 

        return line_osc, line_spec
    except Exception as e:
        print(f"Stream error: {e}")
        return line_osc, line_spec

# Run loop at ~60fps
ani = FuncAnimation(fig, update_plot, interval=16, blit=True, cache_frame_data=False)

print("🎙️ Python DSP Engine Live. Close window to stop.")
plt.tight_layout()
plt.show()

# Cleanup
stream.stop_stream()
stream.close()
p.terminate()
