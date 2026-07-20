import numpy as np

# --- CẤU HÌNH AUDIO ---
SAMPLE_RATE = 16000
FRAME_LENGTH_SEC = 1.0     
OVERLAP_SEC = 0.5          
CHUNK_SAMPLES = int(OVERLAP_SEC * SAMPLE_RATE) 

# --- CẤU HÌNH MFCC ---
N_MFCC = 16
FRAME_LENGTH_MS = 50 
HOP_LENGTH_PERCENT = 0.5 
N_FFT = int(SAMPLE_RATE * FRAME_LENGTH_MS / 1000)
HOP_LENGTH = int(N_FFT * HOP_LENGTH_PERCENT)

# --- CẤU HÌNH AI & LOGIC ---
CRY_THRESHOLD = 0.73

# --- CẤU HÌNH LỌC NHIỄU (NOISE REDUCTION) ---
# Tần số cắt cho Band-pass filter (Hz). Tiếng ồn đường xá thường < 200Hz.
BPF_LOWCUT_FREQ = 250.0  
BPF_HIGHCUT_FREQ = 5000.0

# Ngưỡng Zero Crossing Rate (Cần tinh chỉnh khi test thực tế)
ZCR_MIN_THRESHOLD = 0.04

# --- CẤU HÌNH AGC (Auto Gain Control) ---
TARGET_RMS = 0.05
MAX_GAIN = 10.0
MIN_GAIN = 0.1
ATTACK_TIME = 0.01
RELEASE_TIME = 0.5
ALPHA_ATTACK = np.exp(-1.0 / (SAMPLE_RATE * ATTACK_TIME))
ALPHA_RELEASE = np.exp(-1.0 / (SAMPLE_RATE * RELEASE_TIME))

# --- CẤU HÌNH ĐƯỜNG DẪN ---
MODEL_PATH = "models"

MODEL_FILES = {
    "tflite_int8": f"{MODEL_PATH}/resnet_babycry.tflite",
    "hailo_opt0": f"{MODEL_PATH}/resnet_babycry.hef",
}

INFERENCE_LOG_PATH = "inference_logs"
SYSTEM_LOG_PATH = "system_logs"