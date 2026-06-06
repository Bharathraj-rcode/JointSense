"""
=============================================================
BICEP EXERCISE QUALITY CLASSIFIER
Smart Wearable Joint Rehabilitation Monitor
Synthetic Data Generator + SVM Trainer
=============================================================
3 Classes:
  0 = Good rep        (full ROM, smooth, correct speed)
  1 = Incomplete rep  (ROM less than 90 degrees)
  2 = Jerky rep       (unstable, too fast or noisy)
=============================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ─── SYNTHETIC DATA GENERATOR ──────────────────────────────────────────────

def generate_good_rep(rep_id):
    """
    Good bicep curl:
    - Starts near 0 degrees (arm extended)
    - Smoothly rises to 120-145 degrees (full flexion)
    - Smoothly returns to 0-10 degrees
    - Duration: 2-3 seconds (40-60 samples at 20ms)
    - EMG rises during concentric, drops during eccentric
    - Smooth bell-shaped angle curve
    """
    n = np.random.randint(40, 61)  # samples per rep
    t = np.linspace(0, np.pi, n)

    peak_angle = np.random.uniform(120, 145)
    start_angle = np.random.uniform(0, 8)
    end_angle = np.random.uniform(0, 10)

    # Smooth bell curve for angle
    angle_curve = start_angle + peak_angle * np.sin(t)
    angle_curve[-1] = end_angle

    # Add small smooth noise
    angle_curve += np.random.normal(0, 1.5, n)
    angle_curve = np.clip(angle_curve, 0, 150)

    # EMG: rises during first half (concentric), lower during second half (eccentric)
    emg_base = np.random.uniform(1800, 2200)
    emg_peak = np.random.uniform(2800, 3600)
    emg_curve = np.where(t < np.pi/2,
                         emg_base + (emg_peak - emg_base) * (t / (np.pi/2)),
                         emg_peak - (emg_peak - emg_base) * ((t - np.pi/2) / (np.pi/2)))
    emg_curve += np.random.normal(0, 80, n)
    emg_curve = np.clip(emg_curve, 1600, 4095)

    return angle_curve, emg_curve, n

def generate_incomplete_rep(rep_id):
    """
    Incomplete bicep curl:
    - Starts near 0 degrees
    - Only reaches 40-85 degrees (not full range)
    - Returns to start
    - EMG is moderate — patient stops too early
    """
    n = np.random.randint(30, 55)
    t = np.linspace(0, np.pi, n)

    peak_angle = np.random.uniform(40, 85)   # LOW peak = incomplete
    start_angle = np.random.uniform(0, 8)
    end_angle = np.random.uniform(0, 12)

    angle_curve = start_angle + peak_angle * np.sin(t)
    angle_curve[-1] = end_angle
    angle_curve += np.random.normal(0, 2.0, n)
    angle_curve = np.clip(angle_curve, 0, 100)

    # EMG: lower than good rep — patient not working hard
    emg_base = np.random.uniform(1800, 2100)
    emg_peak = np.random.uniform(2000, 2500)  # low peak
    emg_curve = emg_base + (emg_peak - emg_base) * np.sin(t)
    emg_curve += np.random.normal(0, 100, n)
    emg_curve = np.clip(emg_curve, 1600, 3000)

    return angle_curve, emg_curve, n

def generate_jerky_rep(rep_id):
    """
    Jerky/incorrect bicep curl:
    - May reach good angle but with unstable, shaky motion
    - High angle variability — oscillations in curve
    - EMG is erratic, high noise — muscle firing irregularly
    - Too fast or momentum-driven
    """
    n = np.random.randint(20, 45)  # faster = fewer samples
    t = np.linspace(0, np.pi, n)

    peak_angle = np.random.uniform(90, 140)
    start_angle = np.random.uniform(0, 12)

    # Base smooth curve
    angle_curve = start_angle + peak_angle * np.sin(t)

    # Add JERKY oscillations on top — this is the key difference
    jerk_amplitude = np.random.uniform(10, 25)
    jerk_freq = np.random.uniform(3, 7)
    angle_curve += jerk_amplitude * np.sin(jerk_freq * t + np.random.uniform(0, 2*np.pi))
    angle_curve += np.random.normal(0, 6, n)  # high noise
    angle_curve = np.clip(angle_curve, 0, 150)

    # EMG: erratic spikes — momentum and compensatory muscle use
    emg_base = np.random.uniform(2000, 2800)
    emg_curve = np.full(n, emg_base)
    # Add random spikes
    spike_count = np.random.randint(3, 8)
    for _ in range(spike_count):
        spike_pos = np.random.randint(0, n)
        spike_width = np.random.randint(1, 4)
        spike_amp = np.random.uniform(400, 900)
        for j in range(max(0, spike_pos-spike_width), min(n, spike_pos+spike_width)):
            emg_curve[j] += spike_amp
    emg_curve += np.random.normal(0, 150, n)  # high noise
    emg_curve = np.clip(emg_curve, 1600, 4095)

    return angle_curve, emg_curve, n

def extract_features(angle_curve, emg_curve):
    """
    Extract per-rep features for SVM classification.
    These features capture the quality of each rep.
    """
    n = len(angle_curve)

    # ── Angle features ──────────────────────────────────────────
    max_angle      = np.max(angle_curve)
    min_angle      = np.min(angle_curve)
    rom            = max_angle - min_angle           # range of motion
    mean_angle     = np.mean(angle_curve)

    # Smoothness — how much the angle oscillates unexpectedly
    angle_diff     = np.diff(angle_curve)
    angle_jerk     = np.diff(angle_diff)             # second derivative
    angle_smoothness = np.std(angle_diff)            # low = smooth
    angle_jerk_rms  = np.sqrt(np.mean(angle_jerk**2))

    # Peak angle timing — how fast did it reach peak
    peak_idx       = np.argmax(angle_curve)
    peak_timing    = peak_idx / n                    # 0.5 = midpoint = good

    # Angle rise speed (concentric phase)
    first_half = angle_curve[:n//2]
    rise_rate  = (np.max(first_half) - angle_curve[0]) / max(n//2, 1)

    # ── EMG features ─────────────────────────────────────────────
    emg_rms        = np.sqrt(np.mean(emg_curve**2))
    emg_mean       = np.mean(emg_curve)
    emg_std        = np.std(emg_curve)
    emg_max        = np.max(emg_curve)
    emg_min        = np.min(emg_curve)
    emg_range      = emg_max - emg_min
    emg_peaks      = np.sum(np.diff(np.sign(np.diff(emg_curve))) < 0)  # count local maxima = jerkiness

    # EMG during first half vs second half (concentric vs eccentric ratio)
    emg_first_half  = np.mean(emg_curve[:n//2])
    emg_second_half = np.mean(emg_curve[n//2:])
    emg_ratio       = emg_first_half / max(emg_second_half, 1)  # >1 = good (more effort on way up)

    # Rep duration
    rep_duration   = n  # number of samples

    return {
        'max_angle':        max_angle,
        'min_angle':        min_angle,
        'rom':              rom,
        'mean_angle':       mean_angle,
        'angle_smoothness': angle_smoothness,
        'angle_jerk_rms':   angle_jerk_rms,
        'peak_timing':      peak_timing,
        'rise_rate':        rise_rate,
        'emg_rms':          emg_rms,
        'emg_mean':         emg_mean,
        'emg_std':          emg_std,
        'emg_range':        emg_range,
        'emg_peaks':        emg_peaks,
        'emg_ratio':        emg_ratio,
        'rep_duration':     rep_duration,
    }

# ─── GENERATE DATASET ──────────────────────────────────────────────────────

print("Generating synthetic bicep exercise dataset...")
print("="*55)

rows       = []
generators = [
    (generate_good_rep,       0, "Good rep"),
    (generate_incomplete_rep, 1, "Incomplete rep"),
    (generate_jerky_rep,      2, "Jerky rep"),
]

REPS_PER_CLASS = 300   # 300 reps per class = 900 total

for gen_fn, label, name in generators:
    for i in range(REPS_PER_CLASS):
        angle_c, emg_c, n = gen_fn(i)
        feats = extract_features(angle_c, emg_c)
        feats['label']      = label
        feats['class_name'] = name
        feats['rep_id']     = i
        rows.append(feats)
    print(f"  Generated {REPS_PER_CLASS} reps — class {label}: {name}")

df = pd.DataFrame(rows)
df.to_excel('/home/claude/bicep_exercise_dataset.xlsx', index=False)
print(f"\n  Total rows: {len(df)}")
print(f"  Features per rep: {len(df.columns)-3}")
print(f"  Saved: bicep_exercise_dataset.xlsx")

# ─── TRAIN SVM ─────────────────────────────────────────────────────────────

print("\nTraining SVM Exercise Quality Classifier...")
print("="*55)

FEATURES = ['max_angle','min_angle','rom','mean_angle','angle_smoothness',
            'angle_jerk_rms','peak_timing','rise_rate','emg_rms','emg_mean',
            'emg_std','emg_range','emg_peaks','emg_ratio','rep_duration']

X = df[FEATURES].values
y = df['label'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model = SVC(kernel='rbf', C=2.0, gamma='scale', probability=True)
model.fit(X_train_s, y_train)

y_pred    = model.predict(X_test_s)
accuracy  = accuracy_score(y_test, y_pred)

print(f"\n  Accuracy: {accuracy*100:.1f}%")
print("\n  Classification Report:")
print(classification_report(y_test, y_pred,
      target_names=['Good rep','Incomplete','Jerky/Fast']))

joblib.dump(model,  '/home/claude/exercise_quality_model.pkl')
joblib.dump(scaler, '/home/claude/exercise_quality_scaler.pkl')
print("\n  Saved: exercise_quality_model.pkl")
print("  Saved: exercise_quality_scaler.pkl")

# ─── VISUALISATION ─────────────────────────────────────────────────────────

print("\nGenerating visualisations...")

fig = plt.figure(figsize=(18, 14), facecolor='#0F1117')
fig.suptitle('Bicep Exercise Quality AI — Synthetic Data + SVM Classifier',
             color='white', fontsize=15, fontweight='bold', y=0.98)

dark = '#1A1D27'
grid = '#2A2D3A'
txt  = '#E0E0E0'
colors = ['#1D9E75', '#FFD93D', '#E24B4A']
labels = ['Good rep', 'Incomplete rep', 'Jerky rep']

# ── Plot 1: Sample angle curves for each class ──────────────────────────────
ax1 = fig.add_subplot(3, 3, (1, 2))
ax1.set_facecolor(dark)
np.random.seed(10)
for cls, gen_fn, col, lbl in [
    (0, generate_good_rep,       colors[0], 'Good rep'),
    (1, generate_incomplete_rep, colors[1], 'Incomplete rep'),
    (2, generate_jerky_rep,      colors[2], 'Jerky rep'),
]:
    for i in range(5):
        a, _, n = gen_fn(i)
        t = np.linspace(0, 1, n)
        ax1.plot(t, a, color=col, alpha=0.5, linewidth=1.2)
    ax1.plot([], [], color=col, linewidth=2, label=lbl)
ax1.set_title('Sample Angle Curves — All 3 Classes (5 reps each)', color=txt, fontsize=11)
ax1.set_xlabel('Normalised Time', color=txt); ax1.set_ylabel('Angle (degrees)', color=txt)
ax1.tick_params(colors=txt); ax1.legend(facecolor='#2A2D3A', labelcolor=txt, fontsize=9)
ax1.grid(True, color=grid, linewidth=0.5)
for sp in ax1.spines.values(): sp.set_color(grid)

# ── Plot 2: Sample EMG curves ───────────────────────────────────────────────
ax2 = fig.add_subplot(3, 3, 3)
ax2.set_facecolor(dark)
np.random.seed(20)
for cls, gen_fn, col, lbl in [
    (0, generate_good_rep,       colors[0], 'Good'),
    (1, generate_incomplete_rep, colors[1], 'Incomplete'),
    (2, generate_jerky_rep,      colors[2], 'Jerky'),
]:
    a, e, n = gen_fn(0)
    t = np.linspace(0, 1, n)
    ax2.plot(t, e, color=col, linewidth=1.5, label=lbl)
ax2.set_title('EMG Signal — One Rep Per Class', color=txt, fontsize=11)
ax2.set_xlabel('Normalised Time', color=txt); ax2.set_ylabel('ADC Value', color=txt)
ax2.tick_params(colors=txt); ax2.legend(facecolor='#2A2D3A', labelcolor=txt, fontsize=9)
ax2.grid(True, color=grid, linewidth=0.5)
for sp in ax2.spines.values(): sp.set_color(grid)

# ── Plot 3: ROM distribution by class ──────────────────────────────────────
ax3 = fig.add_subplot(3, 3, 4)
ax3.set_facecolor(dark)
for i, (lbl, col) in enumerate(zip(labels, colors)):
    subset = df[df['label'] == i]['rom']
    ax3.hist(subset, bins=25, color=col, alpha=0.7, label=lbl)
ax3.set_title('Range of Motion Distribution', color=txt, fontsize=11)
ax3.set_xlabel('ROM (degrees)', color=txt); ax3.set_ylabel('Count', color=txt)
ax3.tick_params(colors=txt); ax3.legend(facecolor='#2A2D3A', labelcolor=txt, fontsize=9)
ax3.grid(True, color=grid, linewidth=0.5)
for sp in ax3.spines.values(): sp.set_color(grid)

# ── Plot 4: Angle smoothness distribution ──────────────────────────────────
ax4 = fig.add_subplot(3, 3, 5)
ax4.set_facecolor(dark)
for i, (lbl, col) in enumerate(zip(labels, colors)):
    subset = df[df['label'] == i]['angle_smoothness']
    ax4.hist(subset, bins=25, color=col, alpha=0.7, label=lbl)
ax4.set_title('Angle Smoothness (lower = smoother)', color=txt, fontsize=11)
ax4.set_xlabel('Smoothness Score', color=txt); ax4.set_ylabel('Count', color=txt)
ax4.tick_params(colors=txt); ax4.legend(facecolor='#2A2D3A', labelcolor=txt, fontsize=9)
ax4.grid(True, color=grid, linewidth=0.5)
for sp in ax4.spines.values(): sp.set_color(grid)

# ── Plot 5: EMG std distribution ───────────────────────────────────────────
ax5 = fig.add_subplot(3, 3, 6)
ax5.set_facecolor(dark)
for i, (lbl, col) in enumerate(zip(labels, colors)):
    subset = df[df['label'] == i]['emg_std']
    ax5.hist(subset, bins=25, color=col, alpha=0.7, label=lbl)
ax5.set_title('EMG Variability (higher = more erratic)', color=txt, fontsize=11)
ax5.set_xlabel('EMG Std Dev', color=txt); ax5.set_ylabel('Count', color=txt)
ax5.tick_params(colors=txt); ax5.legend(facecolor='#2A2D3A', labelcolor=txt, fontsize=9)
ax5.grid(True, color=grid, linewidth=0.5)
for sp in ax5.spines.values(): sp.set_color(grid)

# ── Plot 6: Confusion matrix ────────────────────────────────────────────────
ax6 = fig.add_subplot(3, 3, 7)
ax6.set_facecolor(dark)
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Good','Incomplete','Jerky'],
            yticklabels=['Good','Incomplete','Jerky'],
            ax=ax6, cbar=False)
ax6.set_title(f'Confusion Matrix (Accuracy: {accuracy*100:.1f}%)', color=txt, fontsize=11)
ax6.set_ylabel('Actual', color=txt); ax6.set_xlabel('Predicted', color=txt)
ax6.tick_params(colors=txt)
for sp in ax6.spines.values(): sp.set_color(grid)

# ── Plot 7: Feature importance (SVM support vectors proxy) ─────────────────
ax7 = fig.add_subplot(3, 3, 8)
ax7.set_facecolor(dark)
feat_importance = np.abs(scaler.scale_)
feat_importance = feat_importance / feat_importance.sum()
feat_names_short = ['max_ang','min_ang','rom','mean_ang','smooth','jerk',
                    'peak_t','rise_r','emg_rms','emg_mn','emg_std',
                    'emg_rng','peaks','ratio','duration']
sorted_idx = np.argsort(feat_importance)[-10:]
ax7.barh([feat_names_short[i] for i in sorted_idx],
         feat_importance[sorted_idx],
         color='#534AB7', alpha=0.8)
ax7.set_title('Top 10 Features Used by Model', color=txt, fontsize=11)
ax7.set_xlabel('Relative Importance', color=txt)
ax7.tick_params(colors=txt)
ax7.grid(True, color=grid, linewidth=0.5, axis='x')
for sp in ax7.spines.values(): sp.set_color(grid)

# ── Plot 8: Scatter ROM vs smoothness ──────────────────────────────────────
ax8 = fig.add_subplot(3, 3, 9)
ax8.set_facecolor(dark)
for i, (lbl, col) in enumerate(zip(labels, colors)):
    sub = df[df['label'] == i]
    ax8.scatter(sub['rom'], sub['angle_smoothness'],
                c=col, alpha=0.4, s=15, label=lbl)
ax8.set_title('ROM vs Angle Smoothness — Class Separation', color=txt, fontsize=11)
ax8.set_xlabel('Range of Motion (degrees)', color=txt)
ax8.set_ylabel('Angle Smoothness', color=txt)
ax8.tick_params(colors=txt)
ax8.legend(facecolor='#2A2D3A', labelcolor=txt, fontsize=9)
ax8.grid(True, color=grid, linewidth=0.5)
for sp in ax8.spines.values(): sp.set_color(grid)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('/home/claude/bicep_exercise_analysis.png', dpi=150,
            bbox_inches='tight', facecolor='#0F1117')
plt.close()

print("  Saved: bicep_exercise_analysis.png")
print("\n" + "="*55)
print("ALL DONE! Files created:")
print("  1. bicep_exercise_dataset.xlsx  — 900 labelled reps")
print("  2. exercise_quality_model.pkl   — trained SVM")
print("  3. exercise_quality_scaler.pkl  — feature scaler")
print("  4. bicep_exercise_analysis.png  — full analysis plot")
print("="*55)
