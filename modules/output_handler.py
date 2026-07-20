import threading
import queue
import logging
import numpy as np
import csv
import time
from datetime import datetime
from collections import deque

class OutputThread(threading.Thread):
    def __init__(self, output_queue, stop_event, log_file="inference_metrics.csv"):
        super().__init__(name="Out_Thread")
        self.output_queue = output_queue
        self.stop_event = stop_event
        self.log_file = log_file
        
        # Mảng lưu trữ cho 4 giai đoạn
        self.audio_latencies = []
        self.mfcc_latencies = []
        self.infer_latencies = []
        self.e2e_latencies = [] 
        self.sample_count = 0 
        
        # --- LOGIC CỬA SỔ TRƯỢT (SLIDING WINDOW) ---
        self.cry_timestamps = deque()  # Hàng đợi lưu thời điểm phát hiện tiếng khóc
        self.TIME_WINDOW_SEC = 4.0     # Khoảng thời gian theo dõi (5 giây)
        self.MIN_FRAMES_ALERT = 2      # Số frame tối thiểu cần đạt để báo động

        with open(self.log_file, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "Status", "Probability", "Diagnosis", "Diagnosis_Prob", 
                             "Audio_ms", "MFCC_ms", "Infer_ms", "End2End_ms"])

    def run(self):
        logging.info(f"[OUTPUT] Starting output module... (Alert logic: trigger when {self.MIN_FRAMES_ALERT} crying frames are detected within {self.TIME_WINDOW_SEC}s)")
        
        with open(self.log_file, mode='a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            while not self.stop_event.is_set():
                try:
                    res = self.output_queue.get(timeout=1.0)
                    
                    current_time = time.perf_counter()
                    
                    audio_latency = res.get("audio_time_ms", 0.0)
                    mfcc_latency = res.get("mfcc_time_ms", 0.0)
                    infer_latency = res.get("infer_time_ms", 0.0)
                    capture_time = res.get("capture_time", 0.0)
                    
                    if capture_time > 0:
                        e2e_latency = (current_time - capture_time) * 1000
                    else:
                        e2e_latency = 0.0
                    
                    if e2e_latency > 0: 
                        self.audio_latencies.append(audio_latency)
                        self.mfcc_latencies.append(mfcc_latency)
                        self.infer_latencies.append(infer_latency)
                        self.e2e_latencies.append(e2e_latency)
                        self.sample_count += 1
                        
                    timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                    status = res.get("status", "Normal")
                    prob = res.get("prob", 0.0)
                    diagnosis = res.get("diagnosis", "None")
                    diag_prob = res.get("diag_prob", 0.0)
                    
                    # if status == "Crying":
                    writer.writerow([timestamp, status, f"{prob:.4f}", diagnosis, f"{diag_prob:.4f}", 
                                    f"{audio_latency:.2f}", f"{mfcc_latency:.2f}", 
                                    f"{infer_latency:.2f}", f"{e2e_latency:.2f}"])
                    f.flush()
                    
                    # --- KIỂM TRA LOGIC BÁO ĐỘNG ---
                    if status == "Crying":
                        # Ghi nhận mốc thời gian của frame khóc này
                        self.cry_timestamps.append(current_time)
                        
                    # 1. Dọn dẹp các mốc thời gian đã cũ (quá 5 giây)
                    while self.cry_timestamps and (current_time - self.cry_timestamps[0] > self.TIME_WINDOW_SEC):
                        self.cry_timestamps.popleft()
                        
                    # # # 2. Kiểm tra xem trong cửa sổ 5s hiện tại có đủ 5 frames chưa?
                    if len(self.cry_timestamps) >= self.MIN_FRAMES_ALERT:
                        logging.warning(f"[ALERT] Crying detected!") # ({self.MIN_FRAMES_ALERT} frames / {self.TIME_WINDOW_SEC}s)")
                        # logging.warning(f"   -> Diagnosis: {diagnosis} | Probability: {diag_prob:.2f}")
                        # logging.info(f"   -> Latency [Audio: {audio_latency:.1f}ms | MFCC: {mfcc_latency:.1f}ms | AI: {infer_latency:.1f}ms | Total E2E: {e2e_latency:.1f}ms]")
                        
                        # logging.warning(f"[ALERT] Continuous crying detected! You may leave your baby alone inside car.")

                        # 3. Xóa lịch sử để không bị spam log liên tục cho các frame tiếp theo
                        self.cry_timestamps.clear()
                        
                except queue.Empty:
                    continue

    def print_report(self):
        if self.e2e_latencies:
            audio_p50, audio_p99 = np.percentile(self.audio_latencies, 50), np.percentile(self.audio_latencies, 99)
            mfcc_p50, mfcc_p99 = np.percentile(self.mfcc_latencies, 50), np.percentile(self.mfcc_latencies, 99)
            infer_p50, infer_p99 = np.percentile(self.infer_latencies, 50), np.percentile(self.infer_latencies, 99)
            e2e_p50, e2e_p99 = np.percentile(self.e2e_latencies, 50), np.percentile(self.e2e_latencies, 99)
            
            logging.info("="*50)
            logging.info(f"Total AI inference samples: {self.sample_count} frames")
            logging.info("[LATENCY] Stage-by-stage latency analysis:")
            logging.info(f"   1. Audio capture (overhead): P50 = {audio_p50:>6.2f} ms | P99 = {audio_p99:>6.2f} ms")
            logging.info(f"   2. MFCC & AGC processing:    P50 = {mfcc_p50:>6.2f} ms | P99 = {mfcc_p99:>6.2f} ms")
            logging.info(f"   3. AI model inference:       P50 = {infer_p50:>6.2f} ms | P99 = {infer_p99:>6.2f} ms")
            logging.info("-" * 50)
            logging.info(f"[E2E] Full pipeline latency: P50 = {e2e_p50:>6.2f} ms | P99 = {e2e_p99:>6.2f} ms")
            logging.info("="*50)
            logging.info("* Note: E2E = Audio capture + MFCC + AI inference + queue waiting overhead.")