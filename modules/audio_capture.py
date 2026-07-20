import threading
import queue
import time
import sounddevice as sd
import logging
from config import SAMPLE_RATE, OVERLAP_SEC
from scipy.signal import decimate

HW_SAMPLE_RATE = 48000
DOWNSAMPLE_FACTOR = HW_SAMPLE_RATE // SAMPLE_RATE

class AudioCaptureThread(threading.Thread):
    def __init__(self, audio_queue, stop_event, device_id=0):
        super().__init__(name="AudioThread")
        self.audio_queue = audio_queue
        self.stop_event = stop_event
        self.device_id = device_id
        
        self.raw_queue = queue.Queue()

    def audio_callback(self, indata, frames, time_info, status):
        if status and status.input_overflow:
            pass 
        elif status:
            logging.warning(f"Audio status: {status}")
            
        # FIX 1: Tuyệt đối không dùng raise sd.CallbackStop() nữa
        # Chỉ return để thoát sớm, không báo hiệu ngắt từ callback
        if self.stop_event.is_set():
            return
        
        capture_time = time.perf_counter() 
        
        try:
            self.raw_queue.put_nowait({
                "raw_audio": indata[:, 0].copy(),
                "timestamp": capture_time
            })
        except queue.Full:
            pass 

    def run(self):
        logging.info(f"[AUDIO] Starting audio capture at {HW_SAMPLE_RATE}Hz, downsampling to {SAMPLE_RATE}Hz...")
        # print(f"DEBUG: device_id type: {type(self.device_id)}, value: {self.device_id}")
        # FIX 2: Bỏ 'with', khởi tạo stream thủ công để dễ kiểm soát lúc shutdown
        stream = sd.InputStream(samplerate=HW_SAMPLE_RATE, channels=1, device=self.device_id,
                                blocksize=int(HW_SAMPLE_RATE * OVERLAP_SEC), callback=self.audio_callback, latency='high')
        stream.start()
        
        try:
            while not self.stop_event.is_set():
                try:
                    data = self.raw_queue.get(timeout=0.1)
                    
                    raw_audio_chunk = data["raw_audio"]
                    capture_time = data["timestamp"]
                    
                    start_audio_process = time.perf_counter()
                    
                    if DOWNSAMPLE_FACTOR > 1:
                        audio_chunk = decimate(raw_audio_chunk, DOWNSAMPLE_FACTOR)
                    else:
                        audio_chunk = raw_audio_chunk
                    
                    audio_time_ms = (time.perf_counter() - start_audio_process) * 1000
                    
                    try:
                        self.audio_queue.put_nowait({
                            "audio": audio_chunk,
                            "timestamp": capture_time,
                            "audio_time_ms": audio_time_ms
                        })
                    except queue.Full:
                        pass
                        
                except queue.Empty:
                    continue
        finally:
            # FIX 3: Khối finally luôn chạy khi vòng lặp kết thúc (do bấm Ctrl+C)
            logging.info("[AUDIO] Đang ép ngắt kết nối phần cứng âm thanh...")
            stream.abort()  # Cắt đứt ngay lập tức, vứt bỏ toàn bộ bộ đệm đang kẹt
            stream.close()  # Giải phóng tài nguyên an toàn
            logging.info("[AUDIO] Đã đóng stream thành công.")