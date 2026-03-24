#include <iostream>
#include <vector>
#include <complex>
#include <cmath>
#include <iomanip>
#include <random>

using namespace std;

const double PI = 3.14159265358979323846;
typedef complex<double> Complex;

// ── 1. Hanning Window Function ──
// Reduces spectral leakage before performing FFT
void applyHanningWindow(vector<double>& signal) {
    int N = signal.size();
    for (int i = 0; i < N; ++i) {
        double multiplier = 0.5 * (1.0 - cos(2.0 * PI * i / (N - 1)));
        signal[i] *= multiplier;
    }
}

// ── 2. Cooley-Tukey Fast Fourier Transform (In-Place) ──
// Transforms Time-Domain waveform into Frequency-Domain spectrum (O(N log N))
void fft(vector<Complex>& x) {
    int N = x.size();
    if (N <= 1) return;

    // Bit-reversal permutation
    for (int i = 1, j = 0; i < N; i++) {
        int bit = N >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) swap(x[i], x[j]);
    }

    // Cooley-Tukey Decimation-in-Time
    for (int len = 2; len <= N; len <<= 1) {
        double angle = -2.0 * PI / len;
        Complex wlen(cos(angle), sin(angle));
        for (int i = 0; i < N; i += len) {
            Complex w(1.0, 0.0);
            for (int j = 0; j < len / 2; j++) {
                Complex u = x[i + j];
                Complex v = x[i + j + len / 2] * w;
                x[i + j] = u + v;
                x[i + j + len / 2] = u - v;
                w *= wlen;
            }
        }
    }
}

// ── 3. Oscilloscope Trigger Simulator ──
// Finds the first zero-crossing (negative to positive) to stabilize waveform
int triggerOscilloscope(const vector<double>& buffer) {
    for (size_t i = 0; i < buffer.size() - 1; i++) {
        if (buffer[i] < 0.0 && buffer[i + 1] >= 0.0) {
            return i; // Trigger found
        }
    }
    return 0; // Fallback if no trigger
}

// ── Main DSP Pipeline ──
int main() {
    cout << "🔭 Celestial Signal Analyzer v2 (C++ Bare-Metal DSP Engine)\n";
    cout << "-----------------------------------------------------------\n";

    const int FFT_SIZE = 1024;
    const int SAMPLE_RATE = 44100;
    
    // Simulate capturing a 1000 Hz Tone + High-Frequency Noise from a Microphone
    vector<double> mic_buffer(FFT_SIZE);
    mt19937 gen(1337);
    normal_distribution<double> noise(0.0, 0.1); // Small white noise
    
    for (int i = 0; i < FFT_SIZE; i++) {
        double time = (double)i / SAMPLE_RATE;
        // 1000 Hz sine wave + background noise
        mic_buffer[i] = sin(2.0 * PI * 1000.0 * time) + noise(gen); 
    }

    // Apply Trigger to find start of waveform
    int trigger_idx = triggerOscilloscope(mic_buffer);
    cout << "[✔] Oscilloscope Trigger Locked at Sample Index: " << trigger_idx << "\n\n";

    // Prepare for FFT
    applyHanningWindow(mic_buffer);
    vector<Complex> fft_buffer(FFT_SIZE);
    
    for (int i = 0; i < FFT_SIZE; i++) {
        fft_buffer[i] = Complex(mic_buffer[i], 0); // Real parts only initially
    }

    // Process FFT
    fft(fft_buffer);

    // Calculate Magnitudes and plot Console-Based Spectrum Analyzer
    cout << "📊 FFT Spectrum Output (Magnitude)\n";
    cout << "------------------------------------\n";
    
    double max_magnitude = 0;
    double peak_hz = 0;

    // Only iterate through first half (Nyquist limit)
    for (int i = 0; i < FFT_SIZE / 2; i += 10) { // Step by 10 for terminal printing
        double real = fft_buffer[i].real();
        double imag = fft_buffer[i].imag();
        double magnitude = (2.0 / FFT_SIZE) * sqrt((real * real) + (imag * imag));
        
        double frequency_hz = (double)i * ((double)SAMPLE_RATE / FFT_SIZE);
        
        // Peak detector
        if (magnitude > max_magnitude) {
            max_magnitude = magnitude;
            peak_hz = frequency_hz;
        }

        // Only print up to ~3000 Hz for the terminal
        if (frequency_hz > 3000) continue;

        // ASCII Bars for Waterfall/Spectrum
        int bar_length = (int)(magnitude * 50); // Scale up for terminal display
        cout << setw(5) << (int)frequency_hz << " Hz | " << string(bar_length, 'X') << "\n";
    }

    cout << "\n🎯 LIVE PEAK FREQUENCY DETECTED: " << peak_hz << " Hz\n";
    cout << "-----------------------------------------------------------\n";

    return 0;
}
