"""
=============================================================
LIVE EXERCISE QUALITY DASHBOARD
Reads ESP32 serial data → classifies each bicep curl rep
in real time using the trained SVM model
=============================================================
Run: python3 exercise_quality_dashboard.py
Change PORT to your ESP32 COM port
=============================================================
"""

import serial
import re
import threading
import time
import numpy as np
import joblib
import tkinter as tk
from tkinter import font
from collections import deque
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# ── Config ───────────────────────────────────────────────────────────────────
PORT  = 'COM5'      # Change to your port: Windows=COM5, Mac/Linux=/dev/ttyUSB0
BAUD  = 115200
WIN_SAMPLES = 100   # samples to display on angle graph

# ── Load model ───────────────────────────────────────────────────────────────
try:
    model  = joblib.load('exercise_quality_model.pkl')
    scaler = joblib.load('exercise_quality_scaler.pkl')
    print("Model loaded successfully")
except:
    print("Model files not found — run bicep_exercise_ai.py first")
    exit()

# ── Rep buffer — collect one rep worth of data ────────────────────────────────
rep_angle_buf  = []
rep_emg_buf    = []
collecting_rep = False
rep_threshold  = 700     # angle crosses this = rep started
rep_end_thresh = 30      # angle drops below this = rep ended
last_result    = "Waiting for rep..."
result_color   = "#888888"
rep_count      = 0
good_count     = 0
incomplete_count = 0
jerky_count    = 0

# ── Display buffers ───────────────────────────────────────────────────────────
angle_buf = deque([0]*WIN_SAMPLES, maxlen=WIN_SAMPLES)
emg_buf   = deque([0]*WIN_SAMPLES, maxlen=WIN_SAMPLES)

def extract_features(angle_curve, emg_curve):
    n = max(len(angle_curve), 2)
    angle_curve = np.array(angle_curve, dtype=float)
    emg_curve   = np.array(emg_curve,   dtype=float)

    max_angle       = np.max(angle_curve)
    min_angle       = np.min(angle_curve)
    rom             = max_angle - min_angle
    mean_angle      = np.mean(angle_curve)
    angle_diff      = np.diff(angle_curve)
    angle_smoothness= np.std(angle_diff) if len(angle_diff) > 0 else 0
    angle_jerk      = np.diff(angle_diff)
    angle_jerk_rms  = np.sqrt(np.mean(angle_jerk**2)) if len(angle_jerk) > 0 else 0
    peak_idx        = np.argmax(angle_curve)
    peak_timing     = peak_idx / n
    first_half      = angle_curve[:n//2]
    rise_rate       = (np.max(first_half) - angle_curve[0]) / max(n//2, 1)
    emg_rms         = np.sqrt(np.mean(emg_curve**2))
    emg_mean        = np.mean(emg_curve)
    emg_std         = np.std(emg_curve)
    emg_max         = np.max(emg_curve)
    emg_min         = np.min(emg_curve)
    emg_range       = emg_max - emg_min
    emg_diff        = np.diff(emg_curve)
    emg_peaks       = int(np.sum(np.diff(np.sign(emg_diff)) < 0)) if len(emg_diff) > 1 else 0
    emg_first_half  = np.mean(emg_curve[:n//2])
    emg_second_half = np.mean(emg_curve[n//2:])
    emg_ratio       = emg_first_half / max(emg_second_half, 1)
    rep_duration    = n

    return np.array([[max_angle, min_angle, rom, mean_angle,
                      angle_smoothness, angle_jerk_rms, peak_timing, rise_rate,
                      emg_rms, emg_mean, emg_std, emg_range,
                      emg_peaks, emg_ratio, rep_duration]])

def classify_rep(angle_buf_rep, emg_buf_rep):
    global last_result, result_color, rep_count
    global good_count, incomplete_count, jerky_count

    if len(angle_buf_rep) < 5:
        return

    features = extract_features(angle_buf_rep, emg_buf_rep)
    features_scaled = scaler.transform(features)
    pred   = model.predict(features_scaled)[0]
    proba  = model.predict_proba(features_scaled)[0]
    conf   = int(max(proba) * 100)
    rep_count += 1

    if pred == 0:
        last_result  = f"Rep {rep_count}: GOOD REP ({conf}%)"
        result_color = "#1D9E75"
        good_count += 1
    elif pred == 1:
        last_result  = f"Rep {rep_count}: INCOMPLETE — extend more! ({conf}%)"
        result_color = "#FFD93D"
        incomplete_count += 1
    else:
        last_result  = f"Rep {rep_count}: JERKY — slow down! ({conf}%)"
        result_color = "#E24B4A"
        jerky_count += 1

    root.after(0, update_result_ui)

# ── GUI ───────────────────────────────────────────────────────────────────────
root = tk.Tk()
root.title("Bicep Exercise Quality Monitor — AI Dashboard")
root.configure(bg='#0F1117')
root.geometry("920x640")
root.resizable(False, False)

tfont = font.Font(family='Helvetica', size=13, weight='bold')
vfont = font.Font(family='Helvetica', size=26, weight='bold')
lfont = font.Font(family='Helvetica', size=11)
rfont = font.Font(family='Helvetica', size=14, weight='bold')

tk.Label(root, text="Bicep Exercise Quality Monitor",
         font=tfont, bg='#0F1117', fg='white').pack(pady=8)

# Result banner
banner_frame = tk.Frame(root, bg='#888888', height=55)
banner_frame.pack(fill='x', padx=10, pady=4)
banner_frame.pack_propagate(False)
banner_lbl = tk.Label(banner_frame, text="Waiting for rep...",
                      font=rfont, bg='#888888', fg='white')
banner_lbl.pack(expand=True)

# Metrics
mf = tk.Frame(root, bg='#0F1117')
mf.pack(fill='x', padx=10, pady=4)

def make_box(parent, title, col):
    f = tk.Frame(parent, bg='#1A1D27', width=175, height=80)
    f.grid(row=0, column=col, padx=5)
    f.pack_propagate(False)
    tk.Label(f, text=title, font=lfont, bg='#1A1D27', fg='#888888').pack(pady=(6,0))
    v = tk.Label(f, text='0', font=vfont, bg='#1A1D27', fg='white')
    v.pack()
    return v

v_total    = make_box(mf, 'Total Reps', 0)
v_good     = make_box(mf, 'Good Reps', 1)
v_incomp   = make_box(mf, 'Incomplete', 2)
v_jerky    = make_box(mf, 'Jerky Reps', 3)
v_angle    = make_box(mf, 'Angle (deg)', 4)

# Charts
fig2, (ax_a, ax_e) = plt.subplots(1, 2, figsize=(9, 2.6), facecolor='#0F1117')
for ax in [ax_a, ax_e]:
    ax.set_facecolor('#1A1D27')
    for sp in ax.spines.values(): sp.set_color('#2A2D3A')
    ax.tick_params(colors='white', labelsize=8)

line_a, = ax_a.plot([], [], color='#4ECDC4', linewidth=1.5)
ax_a.set_title('Live Joint Angle', color='white', fontsize=10)
ax_a.set_ylim(-10, 160); ax_a.set_xlim(0, WIN_SAMPLES)
ax_a.set_ylabel('Degrees', color='white', fontsize=8)
ax_a.axhline(y=100, color='#1D9E75', linestyle='--', linewidth=1, alpha=0.6, label='>100 = full ROM')
ax_a.legend(facecolor='#2A2D3A', labelcolor='white', fontsize=7)

line_e, = ax_e.plot([], [], color='#FF6B6B', linewidth=1.5)
ax_e.set_title('Live EMG Signal', color='white', fontsize=10)
ax_e.set_ylim(0, 4200); ax_e.set_xlim(0, WIN_SAMPLES)
ax_e.set_ylabel('ADC Value', color='white', fontsize=8)

plt.tight_layout(pad=1.5)
canvas2 = FigureCanvasTkAgg(fig2, master=root)
canvas2.get_tk_widget().pack(fill='x', padx=10, pady=4)

# Rep history log
tk.Label(root, text="Rep History", font=lfont, bg='#0F1117', fg='#888888').pack()
log = tk.Text(root, height=5, width=90, bg='#1A1D27', fg='#00FF88',
              font=('Courier', 9), relief='flat')
log.pack(padx=10, pady=4)

def update_result_ui():
    banner_frame.config(bg=result_color)
    banner_lbl.config(bg=result_color, text=last_result)
    v_total.config(text=str(rep_count))
    v_good.config(text=str(good_count), fg='#1D9E75')
    v_incomp.config(text=str(incomplete_count), fg='#FFD93D')
    v_jerky.config(text=str(jerky_count), fg='#E24B4A')
    log.insert('end', last_result + '\n')
    log.see('end')
    if int(log.index('end').split('.')[0]) > 80:
        log.delete('1.0', '5.0')

def update_charts(joint_angle, raw_emg):
    angle_buf.append(joint_angle)
    emg_buf.append(raw_emg)
    line_a.set_data(range(WIN_SAMPLES), list(angle_buf))
    line_e.set_data(range(WIN_SAMPLES), list(emg_buf))
    v_angle.config(text=f"{joint_angle:.1f}")
    canvas2.draw_idle()

# ── Serial thread ─────────────────────────────────────────────────────────────
def read_serial():
    global collecting_rep, rep_angle_buf, rep_emg_buf

    try:
        ser = serial.Serial(PORT, BAUD, timeout=1)
        time.sleep(2)
        log.insert('end', f'Connected to {PORT}\n')

        while True:
            try:
                line = ser.readline().decode('utf-8', errors='ignore').strip()
                m = re.search(
                    r'(\d+),([-\d.]+),([-\d.]+),([\d.]+),(\d+),([\d.]+),(\d),(\d+)', line)
                if m:
                    joint_angle = float(m.group(4))
                    raw_emg     = int(m.group(5))

                    root.after(0, update_charts, joint_angle, raw_emg)

                    # Rep detection using joint angle
                    if not collecting_rep and joint_angle > rep_threshold:
                        collecting_rep = True
                        rep_angle_buf  = []
                        rep_emg_buf    = []

                    if collecting_rep:
                        rep_angle_buf.append(joint_angle)
                        rep_emg_buf.append(raw_emg)

                        if joint_angle < rep_end_thresh and len(rep_angle_buf) > 10:
                            # Rep completed — classify it
                            classify_rep(list(rep_angle_buf), list(rep_emg_buf))
                            collecting_rep = False
                            rep_angle_buf  = []
                            rep_emg_buf    = []

            except Exception:
                pass

    except Exception as e:
        root.after(0, log.insert, 'end', f'Serial error: {e}\nChange PORT in code\n')

threading.Thread(target=read_serial, daemon=True).start()
root.mainloop()
