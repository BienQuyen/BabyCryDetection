import numpy as np
import scipy.signal as signal
from config import (
    BPF_HIGHCUT_FREQ, BPF_LOWCUT_FREQ, TARGET_RMS, MAX_GAIN, MIN_GAIN, ALPHA_ATTACK, ALPHA_RELEASE, 
    SAMPLE_RATE, ZCR_MIN_THRESHOLD
)

# Giao diện chung
class AudioProcessor:
    def process(self, audio_chunk):
        raise NotImplementedError("Phải triển khai phương thức process()")

# Chiến lược 1: Bỏ qua (Dùng để benchmark raw audio)
class PassThroughProcessor(AudioProcessor):
    def process(self, audio_chunk):
        return audio_chunk

# Chiến lược 2: Auto Gain Control
class AutoGainControlProcessor(AudioProcessor):
    def __init__(self):
        self.current_gain = 1.0
        self.smoothed_rms = 0.0

    def process(self, audio_chunk):
        current_rms = np.sqrt(np.mean(np.square(audio_chunk)))
        if current_rms < 1e-6: current_rms = 1e-6

        if current_rms > self.smoothed_rms:
            self.smoothed_rms = ALPHA_ATTACK * self.smoothed_rms + (1 - ALPHA_ATTACK) * current_rms
        else:
            self.smoothed_rms = ALPHA_RELEASE * self.smoothed_rms + (1 - ALPHA_RELEASE) * current_rms

        desired_gain = TARGET_RMS / self.smoothed_rms
        self.current_gain = np.clip(desired_gain, MIN_GAIN, MAX_GAIN)
        
        processed_audio = audio_chunk * self.current_gain
        return np.clip(processed_audio, -1.0, 1.0)

# ==========================================================
# CÁC TÍNH NĂNG MỚI ĐƯỢC THÊM VÀO
# ==========================================================

# Chiến lược 3: Bộ lọc thông dải (Band-Pass Filter) bằng phần mềm
class BandPassFilterProcessor(AudioProcessor):
    def __init__(self, lowcut=BPF_LOWCUT_FREQ, highcut=BPF_HIGHCUT_FREQ, fs=SAMPLE_RATE, order=4):
        """
        Sử dụng bộ lọc Butterworth để loại bỏ tiếng ồn tần số thấp dưới mức lowcut và tần số cao trên mức highcut (mặc định 250Hz và 4500Hz).
        """
        nyq = 0.5 * fs
        low = lowcut / nyq
        high = highcut / nyq
        # Tạo hệ số bộ lọc
        self.b, self.a = signal.butter(order, [low, high], btype='band', analog=False)

    def process(self, audio_chunk):
        # Áp dụng bộ lọc lfilter của SciPy
        filtered_audio = signal.lfilter(self.b, self.a, audio_chunk)
        return filtered_audio.astype(np.float32)

# Chiến lược 4: Zero Crossing Rate Gate (Cổng ZCR)
class ZCRGateProcessor(AudioProcessor):
    def __init__(self, threshold=ZCR_MIN_THRESHOLD):
        """
        Tiếng động cơ xe, tiếng gió trầm thường có ZCR rất thấp.
        Tiếng khóc trẻ em có ZCR cao hơn. Nếu ZCR < threshold, giảm âm thanh về gần 0.
        """
        self.threshold = threshold

    def process(self, audio_chunk):
        # Cộng thêm 1e-10 để tránh lỗi toán học khi tín hiệu bằng 0 hoàn toàn
        signs = np.sign(audio_chunk + 1e-10)
        zcr = 0.5 * np.mean(np.abs(np.diff(signs)))
        
        if zcr < self.threshold:
            # Nếu chỉ là tiếng ồn rầm rì, triệt tiêu 99% âm lượng đoạn chunk này
            return audio_chunk * 0.01 
        
        return audio_chunk

# Chiến lược 5: Kết hợp nhiều bộ lọc (Pipeline)
class AudioPipelineProcessor(AudioProcessor):
    def __init__(self, processors):
        """
        Cho phép chạy nối tiếp nhiều bộ lọc. 
        Ví dụ: Lọc tần số thấp -> Tính ZCR -> Cân bằng âm lượng (AGC)
        """
        self.processors = processors

    def process(self, audio_chunk):
        processed_chunk = audio_chunk
        for processor in self.processors:
            processed_chunk = processor.process(processed_chunk)
        return processed_chunk