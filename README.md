# 🦾 JointSense — Smart Wearable Joint Rehabilitation Monitor

A wearable IoT system for real-time joint angle tracking, rep counting, and muscle fatigue detection during rehabilitation exercises.

## 🔍 Features
- Real-time joint angle measurement using dual MPU-6050 IMUs
- Muscle fatigue detection via AD8232 EMG module
- Complementary filter (α=0.96) for smooth angle readings
- Exercise quality classification using SVM model
- Live Python dashboard with CSV data export
- Rep counting and fatigue alerts

## 🛠️ Tech Stack
| Layer | Technology |
|---|---|
| Microcontroller | ESP32 |
| IMU Sensors | Dual MPU-6050 |
| EMG Module | AD8232 |
| Firmware | Arduino (C++) |
| Dashboard | Python, Tkinter, Pygame |
| ML Model | SVM (scikit-learn) |

## 🔧 Hardware Setup
- ESP32 microcontroller
- 2x MPU-6050 (I2C addresses: 0x68 and 0x69)
- AD8232 ECG/EMG module
- Mounted on joint for angle measurement

## 📁 Project Structure
JointSense/
├── rehab_monitor_firmware.ino
├── files/
│   ├── bicep_exercise_ai.py
│   └── exercise_quality_dashboard.py
└── models/
└── exercise_quality_model.pkl

## ⚙️ Setup
1. Flash `rehab_monitor_firmware.ino` to ESP32
2. Install Python dependencies:
```bash
pip install pyserial numpy scikit-learn pygame tkinter
```
3. Run dashboard:
```bash
python files/exercise_quality_dashboard.py
```

## 👥 Team
- Bharath (Lead)
- Aashika N
- Karthiban B

**Supervisor:** C. Princy Naveena  
**Institution:** Excel Engineering College, Komarapalayam
