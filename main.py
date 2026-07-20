import threading
import queue
import time
import logging
import signal
import sys

from modules.audio_capture import AudioCaptureThread
from modules.mfcc_processor import MFCCProcessorThread
from modules.inference_engine import InferenceThread
from modules.output_handler import OutputThread
from modules.system_profiler import SystemProfilerThread
from modules.audio_processors import (
    BandPassFilterProcessor,
    ZCRGateProcessor, 
    AutoGainControlProcessor, 
    AudioPipelineProcessor
)

from config import MODEL_FILES, INFERENCE_LOG_PATH, SYSTEM_LOG_PATH, BPF_LOWCUT_FREQ, BPF_HIGHCUT_FREQ, ZCR_MIN_THRESHOLD

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(threadName)s] %(message)s')

if __name__ == "__main__":
    logging.info("[START] Starting Audio AI Pipeline System (Headless mode)...")
    
    # 1. Khởi tạo Shared State 
    audio_queue = queue.Queue(maxsize=10)
    mfcc_queue = queue.Queue(maxsize=10)
    output_queue = queue.Queue(maxsize=10)
    stop_event = threading.Event()
    
    # ==========================================
    # CẤU HÌNH BENCHMARK TIỀN XỬ LÝ
    # ==========================================
    # Kịch bản 1: Bật AGC
    # audio_preprocessor = AutoGainControlProcessor()
    
    # Kịch bản 2: Tắt AGC
    my_preprocessor = AudioPipelineProcessor([
        BandPassFilterProcessor(BPF_LOWCUT_FREQ, BPF_HIGHCUT_FREQ), # 1. Chặt đứt tiếng gầm động cơ/bánh xe
        ZCRGateProcessor(ZCR_MIN_THRESHOLD),                     # 2. Chặn các đoạn thu chỉ có tiếng ù ù liên tục
        AutoGainControlProcessor()             # 3. Kéo âm lượng tiếng khóc (nếu có) lên mức chuẩn
    ])
    # ==========================================

    # 2. Khởi tạo các thread 
    t_audio = AudioCaptureThread(audio_queue, stop_event, device_id=0) 
    t_mfcc = MFCCProcessorThread(audio_queue, mfcc_queue, stop_event, preprocessor=my_preprocessor)
    t_infer = InferenceThread(mfcc_queue, output_queue, stop_event, model_path=MODEL_FILES["tflite_int8"])
    t_out = OutputThread(output_queue, stop_event, log_file=f"{INFERENCE_LOG_PATH}/inference_metrics.csv")
    t_profiler = SystemProfilerThread(stop_event, interval=0.1, log_file=f"{SYSTEM_LOG_PATH}/system_metrics.csv")

    # 3. Chạy các thread
    t_out.start()
    t_infer.start()
    t_mfcc.start()
    t_audio.start()
    t_profiler.start()

    # 4. Vòng lặp chính chờ tín hiệu ngắt từ người dùng
    try:
        logging.info("Status: Capturing audio and running inference. Press Ctrl+C to stop and view report...")
        while True:
            time.sleep(1) 
    except KeyboardInterrupt:
        logging.info("[STOP] Ctrl+C received. Preparing to shut down...")
    
    # 5. Dọn dẹp hệ thống an toàn (Graceful Shutdown)
    logging.info("Shutting down background threads...")
    stop_event.set()
    
    t_audio.join()
    t_mfcc.join()
    t_infer.join()
    t_out.join()
    t_profiler.join()
    
    # 6. In báo cáo thống kê ra Terminal
    t_profiler.print_report()
    t_out.print_report()
    
    logging.info("[OK] System shutdown complete.")