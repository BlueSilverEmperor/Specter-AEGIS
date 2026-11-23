import os
import sys
import time
import threading
import random
import numpy as np
import collections
from flask import Flask, render_template
from flask_socketio import SocketIO

# Lazy imports for heavy AI libraries
TORCH_AVAILABLE = False
SCIPY_AVAILABLE = False

# Import fallback AI
try:
    from numpy_ai import NumpyDQN
except ImportError:
    NumpyDQN = None

# Global Objects
AgentD3QN = None
SpectrumCNN = None
torch_ai = None
DEVICE = None
signal = None
torch = None

def load_ai_libs_bg():
    global TORCH_AVAILABLE, SCIPY_AVAILABLE, AgentD3QN, SpectrumCNN, signal, torch, torch_ai, DEVICE
    print("[AI] Background loader started...")
    try:
        import scipy.signal as sig
        signal = sig
        SCIPY_AVAILABLE = True
    except: pass

    try:
        import torch as t
        import torch_ai as tai
        torch_ai = tai
        torch = t
        AgentD3QN = torch_ai.AgentD3QN
        SpectrumCNN = torch_ai.SpectrumCNN
        DEVICE = torch_ai.DEVICE
        TORCH_AVAILABLE = True
        print(f"[AI] Torch Engine Loaded on {DEVICE}.")
    except Exception as e:
        print(f"[AI] Torch Engine Failed: {e}. Using Numpy.")

# Default to Numpy immediately
try:
    from numpy_ai import NumpyDQN
    AgentD3QN = NumpyDQN
    print("[AI] Initializing with Numpy Engine (Instant Start).")
except:
    print("[AI] Warning: No AI engines found.")

# ==========================================
# 1. Configuration & Constants
# ==========================================
CHANNELS = [433.92e6, 2.412e9, 2.437e9, 2.462e9, 5.8e9] 
SAMPLE_RATE = int(2.048e6)
BUFFER_SIZE = 1024 
DEADLINE_MS = 50.0
RF_BANDWIDTH = int(2e6)

try:
    import adi
    SDR_AVAILABLE = True
except ImportError:
    SDR_AVAILABLE = False

# ==========================================
# 2. Web Server Initialization
# ==========================================
app = Flask(__name__)
app.config['SECRET_KEY'] = 'spectral_aegis_secret'
# Increase buffer size for large signal payloads (PSD/IQ)
socketio = SocketIO(app, async_mode='threading', cors_allowed_origins="*", max_http_buffer_size=1e7)

# ==========================================
# 3. DSP & Utilities
# ==========================================
def qpsk_demodulate(samples):
    try:
        power = np.mean(np.abs(samples)**2)
        norm_samples = samples / (np.sqrt(power) + 1e-10)
        return np.real(norm_samples[:200]).tolist(), np.imag(norm_samples[:200]).tolist()
    except:
        return [0.0]*200, [0.0]*200

# ==========================================
# 4. SDR Hardware Threading
# ==========================================
class SpectralAegisSystem:
    def __init__(self):
        self.running = False
        self.sdr = None
        self.current_ch_idx = 0
        self.mode = 'auto'
        self.d3qn_agent = None
        self.cnn_classifier = None
        self.channel_states = [0] * len(CHANNELS)
        
        # LSTM Temporal Memory (Sequence Length = 5)
        self.seq_len = 5
        self.state_history = collections.deque([[0] * len(CHANNELS)] * self.seq_len, maxlen=self.seq_len)
        
        self.prev_state = None
        self.prev_action = None
        self.init_sdr()

    def init_ai(self):
        try:
            action_dim = len(CHANNELS)
            if AgentD3QN and TORCH_AVAILABLE:
                self.cnn_classifier = SpectrumCNN().to(DEVICE)
                self.d3qn_agent = AgentD3QN(state_dim=len(CHANNELS), action_dim=action_dim)
            elif AgentD3QN:
                self.cnn_classifier = None
                self.d3qn_agent = AgentD3QN(action_dim=action_dim)
            print(f"[AI] Initialized with {action_dim} channels.")
        except Exception as e:
            print(f"[AI] Init Error: {e}")

    def init_sdr(self):
        if SDR_AVAILABLE:
            try:
                try:
                    self.sdr = adi.Pluto("usb:")
                except Exception:
                    self.sdr = adi.Pluto("ip:192.168.2.1")
                    
                self.sdr.sample_rate = SAMPLE_RATE
                
                try:
                    self.sdr.rx_lo = int(CHANNELS[self.current_ch_idx])
                    self.sdr.tx_lo = int(CHANNELS[self.current_ch_idx])
                except Exception as e:
                    print(f"Failed to tune to channel {self.current_ch_idx}. Resetting to channel 0.")
                    self.current_ch_idx = 0
                    self.sdr.rx_lo = int(CHANNELS[0])
                    self.sdr.tx_lo = int(CHANNELS[0])

                self.sdr.rx_rf_bandwidth = RF_BANDWIDTH
                self.sdr.rx_buffer_size = BUFFER_SIZE
                self.sdr.gain_control_mode_chan0 = 'manual'
                self.sdr.rx_hardwaregain_chan0 = 40.0
                print("PlutoSDR Hardware Linked.")
            except Exception as e:
                print(f"PlutoSDR Failed: {e}. Hardware Link Lost. Polling for SDR...")
                self.sdr = None

    def capture_data(self):
        if self.sdr:
            try:
                samples = self.sdr.rx()
                # If libiio returns empty or dead arrays when USB is yanked
                if samples is None:
                    print(f"[HW] capture_data failed: samples is None")
                    self.sdr = None
                    return None
                if len(samples) < BUFFER_SIZE:
                    print(f"[HW] capture_data failed: len(samples)={len(samples)} < {BUFFER_SIZE}")
                    self.sdr = None
                    return None
                sig_sum = float(np.sum(np.abs(samples)))
                if sig_sum < 1e-6:
                    print(f"[HW] capture_data failed: sig_sum={sig_sum} < 1e-6")
                    self.sdr = None
                    return None
                return samples
            except Exception as e:
                import traceback
                print(f"[HW] capture_data exception: {e}")
                traceback.print_exc()
                self.sdr = None
        return None

    def _mock_data(self):
        # Generate some noise + signal on active mock chan
        cycle = (time.time() % 15.0)
        active_ch = 0 if cycle < 5 else 1 if cycle < 10 else 2
        noise = (np.random.randn(BUFFER_SIZE) + 1j * np.random.randn(BUFFER_SIZE)) * 0.1
        if self.current_ch_idx == active_ch:
            t = np.arange(BUFFER_SIZE)
            noise += np.exp(1j * 2 * np.pi * 0.1 * t) * 5.0
        return noise

    def lbt_energy_detect(self, samples, threshold=3.0):
        return np.mean(np.abs(samples)**2) > threshold

    def hardware_loop(self):
        # AI might need delayed init if libs load slow
        while not self.d3qn_agent and self.running:
            self.init_ai()
            time.sleep(1)

        print(f"[HW] Thread Running. Mode: {self.mode}")
        while self.running:
            try:
                cycle_start = time.perf_counter() * 1000
                
                # Perception
                samples = self.capture_data()
                if samples is None:
                    socketio.emit('metrics', {'sdr_linked': False})
                    self.init_sdr()
                    time.sleep(1.0)
                    continue
                    
                is_occupied = False
                if SCIPY_AVAILABLE and TORCH_AVAILABLE and self.cnn_classifier:
                    try:
                        f, t, Zxx = signal.stft(samples, fs=SAMPLE_RATE, nperseg=64, return_onesided=False)
                        with torch.no_grad():
                            tensor_stft = torch.tensor(np.abs(Zxx), dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(DEVICE)
                            is_occupied = self.cnn_classifier(tensor_stft).argmax().item() == 1
                    except: is_occupied = self.lbt_energy_detect(samples)
                else: is_occupied = self.lbt_energy_detect(samples)
                
                self.channel_states[self.current_ch_idx] = 1 if is_occupied else 0
                
                # Update temporal sequence
                self.state_history.append(self.channel_states.copy())
                current_state_seq = np.array(self.state_history)

                # Cognition (LSTM Temporal Learning)
                reward = -100.0 if is_occupied else 10.0
                if self.mode == 'auto' and self.d3qn_agent:
                    if self.prev_state is not None:
                        self.d3qn_agent.step(self.prev_state, self.prev_action, reward, current_state_seq, False)
                    next_ch_idx = self.d3qn_agent.select_action(current_state_seq)
                    self.prev_state = current_state_seq.copy()
                    self.prev_action = next_ch_idx
                else:
                    next_ch_idx = self.current_ch_idx

                # Execution
                ho_start = time.perf_counter() * 1000
                if self.current_ch_idx != next_ch_idx:
                    if self.sdr:
                        try:
                            self.sdr.rx_lo = int(CHANNELS[next_ch_idx])
                            self.sdr.tx_lo = int(CHANNELS[next_ch_idx])
                            self.current_ch_idx = next_ch_idx
                        except Exception as e:
                            print(f"[HW] Retune to {CHANNELS[next_ch_idx]} failed: {e}. Staying on {CHANNELS[self.current_ch_idx]}.")
                    else:
                        self.current_ch_idx = next_ch_idx
                ho_time = (time.perf_counter() * 1000) - ho_start

                # Telemetry
                i_vals, q_vals = qpsk_demodulate(samples)
                psd_raw = 10 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(samples)))[::8]**2 + 1e-12)
                
                # Compute signal power (dBm) and latency
                signal_power_linear = float(np.mean(np.abs(samples)**2))
                power_dbm = float(10 * np.log10(signal_power_linear + 1e-12) + 30)  # +30 converts to dBm
                latency_ms = float(round(ho_time, 2))
                cycle_ms = float(round((time.perf_counter() * 1000) - cycle_start, 2))

                socketio.emit('metrics', {
                    'psd': [float(x) for x in psd_raw.tolist()],
                    'i_vals': [float(x) for x in i_vals], 
                    'q_vals': [float(x) for x in q_vals],
                    'cycleTime': cycle_ms,
                    'handoverTime': latency_ms,
                    'latency': latency_ms,
                    'power_dbm': round(power_dbm, 2),
                    'frequency': float(CHANNELS[self.current_ch_idx] / 1e9),
                    'status': 'Occupied' if is_occupied else 'Idle',
                    'lbt_clear': not is_occupied,
                    'reward': float(reward),
                    'ai_loss': float(round(float(getattr(self.d3qn_agent, 'latest_loss', 0.0)), 4)),
                    'epsilon': float(round(float(getattr(self.d3qn_agent, 'epsilon', 0.0)), 3)),
                    'train_steps': int(getattr(self.d3qn_agent, 'train_steps', 0)),
                    'mode': self.mode,
                    'gpu_active': bool(getattr(self.d3qn_agent, 'gpu_active', False)),
                    'sdr_linked': bool(self.sdr)
                })

                elapsed = (time.perf_counter() * 1000) - cycle_start
                if DEADLINE_MS - elapsed > 0:
                    time.sleep((DEADLINE_MS - elapsed) / 1000.0)
            except Exception as e:
                print(f"[HW] Loop Err: {e}")
                time.sleep(1)

    def start(self):
        self.running = True
        threading.Thread(target=self.hardware_loop, daemon=True).start()

spectral_aegis = SpectralAegisSystem()

@app.route('/')
def home():
    return render_template('index.html')

@socketio.on('set_mode')
def handle_set_mode(data):
    spectral_aegis.mode = data.get('mode', 'auto')
    print(f"[CTRL] Mode: {spectral_aegis.mode.upper()}")

@socketio.on('change_frequency')
def handle_change_freq(data):
    try:
        idx = int(data.get('index', 0))
        if 0 <= idx < len(CHANNELS):
            spectral_aegis.current_ch_idx = idx
            # IMPORTANT: Forcing manual mode on manual frequency change to prevent AI override
            spectral_aegis.mode = 'manual'
            print(f"[CTRL] Manual Handover to {CHANNELS[idx]/1e6} MHz. Mode -> MANUAL")
            socketio.emit('mode_update', {'mode': 'manual'})
    except Exception as e:
        print(f"[CTRL] Freq Error: {e}")

if __name__ == '__main__':
    print("[SERVER] Starting Spectral-Aegis v2.3...")
    threading.Thread(target=load_ai_libs_bg, daemon=True).start()
    spectral_aegis.start()
    socketio.run(app, host='0.0.0.0', port=5000, debug=False)
