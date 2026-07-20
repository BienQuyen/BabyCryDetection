import threading
import queue
import time
import numpy as np
import librosa
import logging
from config import *

class MFCCProcessorThread(threading.Thread):
    def __init__(self, audio_queue, mfcc_queue, stop_event, preprocessor=None):
        super().__init__(name="MFCC_Thread")
        self.audio_queue = audio_queue
        self.mfcc_queue = mfcc_queue
        self.stop_event = stop_event
        self.preprocessor = preprocessor
        
        self.ring_buffer = np.zeros(int(SAMPLE_RATE * FRAME_LENGTH_SEC), dtype=np.float32)
        self.target_shape = (N_MFCC, int(SAMPLE_RATE * FRAME_LENGTH_SEC / HOP_LENGTH) + 1)

    def extract_realtime_features(self, y):
        try:
            y_pre = librosa.effects.preemphasis(y, coef=0.90)
            mfccs = librosa.feature.mfcc(y=y_pre, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_fft=N_FFT, hop_length=HOP_LENGTH)
            
            mean = np.mean(mfccs)
            std = np.std(mfccs)
            mfccs_scaled = (mfccs - mean) / (std + 1e-6)
            
            target_width = self.target_shape[1] 
            current_width = mfccs_scaled.shape[1]
            
            if current_width > target_width:
                mfccs_final = mfccs_scaled[:, :target_width]
            else:
                pad_width = target_width - current_width
                mfccs_final = np.pad(mfccs_scaled, ((0, 0), (0, pad_width)), mode='constant')

            return mfccs_final.reshape(1, self.target_shape[0], self.target_shape[1], 1).astype(np.float32)
        except Exception as e:
            logging.error(f"Feature processing error: {e}")
            return None

    def run(self):
        logging.info("[MFCC] Starting MFCC module...")
        while not self.stop_event.is_set():
            try:
                data_packet = self.audio_queue.get(timeout=1.0)
                new_chunk = data_packet["audio"]
                capture_time = data_packet["timestamp"]
                audio_time_ms = data_packet["audio_time_ms"]
                
                # 2. Bắt đầu đo thời gian xử lý MFCC
                start_mfcc = time.perf_counter()
                
                if self.preprocessor:
                    processed_chunk = self.preprocessor.process(new_chunk)
                else:
                    processed_chunk = new_chunk
                
                self.ring_buffer = np.roll(self.ring_buffer, -CHUNK_SAMPLES)
                self.ring_buffer[-CHUNK_SAMPLES:] = processed_chunk 
                
                mfcc_input = self.extract_realtime_features(self.ring_buffer)
                
                # Tính thời gian xử lý MFCC
                mfcc_time_ms = (time.perf_counter() - start_mfcc) * 1000

                if mfcc_input is not None:
                    self.mfcc_queue.put({
                        "mfcc": mfcc_input,
                        "timestamp": capture_time,
                        "audio_time_ms": audio_time_ms,
                        "mfcc_time_ms": mfcc_time_ms
                    })
            except queue.Empty:
                continue