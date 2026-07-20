import threading
import queue
import time
import os
import numpy as np
import logging
from config import CRY_THRESHOLD, CRY_CLASSES

class InferenceThread(threading.Thread):
    def __init__(self, mfcc_queue, output_queue, stop_event, model_path="model.tflite"):
        super().__init__(name="InferThread")
        self.mfcc_queue = mfcc_queue
        self.output_queue = output_queue
        self.stop_event = stop_event
        
        self.model_path = model_path
        self.use_mock = not os.path.exists(model_path)
        self.ext = os.path.splitext(model_path)[1].lower()
        
        if not self.use_mock:
            if self.ext == ".tflite":
                self._init_litert()
            elif self.ext == ".hef":
                self._init_hailo()
            else:
                logging.error(f"Unsupported format {self.ext}. Falling back to MOCK mode.")
                self.use_mock = True

    def _init_litert(self):
        try:
            from ai_edge_litert.interpreter import Interpreter
            self.interpreter = Interpreter(model_path=self.model_path)
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            logging.info("[OK] LiteRT model loaded successfully.")
            # Warm-up stage: run a few dummy inferences to reduce first-inference latency
            dummy_input = np.zeros(self.input_details[0]['shape'], dtype=self.input_details[0]['dtype'])
            for _ in range(3):
                self.interpreter.set_tensor(self.input_details[0]['index'], dummy_input)
                self.interpreter.invoke()
            logging.info("[WARM-UP] LiteRT model warm-up completed.")
        except ImportError:
            self.use_mock = True

    def _init_hailo(self):
        try:
            from hailo_platform import VDevice, HEF, ConfigureParams, InputVStreamParams, OutputVStreamParams, HailoStreamInterface, FormatType, InferVStreams
            self.hef = HEF(self.model_path)
            self.vdevice = VDevice(VDevice.create_params())
            
            configure_params = ConfigureParams.create_from_hef(hef=self.hef, interface=HailoStreamInterface.PCIe)
            self.network_group = self.vdevice.configure(self.hef, configure_params)[0]
            
            self.input_name = self.hef.get_input_vstream_infos()[0].name
            self.output_names = [info.name for info in self.hef.get_output_vstream_infos()]
            
            self.input_vstream_params = InputVStreamParams.make(self.network_group, format_type=FormatType.FLOAT32)
            self.output_vstream_params = OutputVStreamParams.make(self.network_group, format_type=FormatType.FLOAT32)
            logging.info("[OK] Hailo (.hef) model loaded successfully.")
            # Warm-up stage: run a few dummy inferences to reduce first-inference latency
            dummy_input = np.zeros(self.hef.get_input_vstream_infos()[0].shape, dtype=np.float32)
            with self.network_group.activate(self.network_group.create_params()):
                with InferVStreams(self.network_group, self.input_vstream_params, self.output_vstream_params) as pipeline:
                    for _ in range(3):
                        pipeline.infer({self.input_name: dummy_input})
            logging.info("[WARM-UP] Hailo model warm-up completed.")
        except ImportError:
            self.use_mock = True

    def _run_litert(self):
        while not self.stop_event.is_set():
            try:
                data_packet = self.mfcc_queue.get(timeout=1.0)
                mfcc_input = data_packet["mfcc"]
                
                # Nhận thông tin đo lường từ các luồng trước
                capture_time = data_packet["timestamp"]
                audio_time_ms = data_packet.get("audio_time_ms", 0.0)
                mfcc_time_ms = data_packet.get("mfcc_time_ms", 0.0)
                
                start_time = time.perf_counter()
                
                scale_in, zp_in = self.input_details[0]['quantization']
                if scale_in > 0:
                    dt = self.input_details[0]['dtype']
                    q_input = np.clip(np.round((mfcc_input / scale_in) + zp_in), np.iinfo(dt).min, np.iinfo(dt).max).astype(dt)
                    self.interpreter.set_tensor(self.input_details[0]['index'], q_input)
                else:
                    self.interpreter.set_tensor(self.input_details[0]['index'], mfcc_input)
                    
                self.interpreter.invoke()
                
                det_tensor = self.interpreter.get_tensor(self.output_details[0]['index'])
                scale_0, zp_0 = self.output_details[0]['quantization']
                prob_cry = float((det_tensor[0][0] - zp_0) * scale_0) if scale_0 > 0 else float(det_tensor[0][0])
                
                res = {"status": "Normal", "prob": prob_cry, "infer_time_ms": 0.0, "capture_time": capture_time, "audio_time_ms": audio_time_ms, "mfcc_time_ms": mfcc_time_ms}

                if prob_cry > CRY_THRESHOLD:
                    # cls_tensor = self.interpreter.get_tensor(self.output_details[0]['index'])
                    # scale_1, zp_1 = self.output_details[0]['quantization']
                    # cls_probs = (cls_tensor[0].astype(np.float32) - zp_1) * scale_1 if scale_1 > 0 else cls_tensor[0]
                    
                    # best_idx = np.argmax(cls_probs)
                    res.update({"status": "Crying"})
                
                res["infer_time_ms"] = (time.perf_counter() - start_time) * 1000
                self.output_queue.put(res)
            except queue.Empty:
                continue

    def _run_hailo(self):
        from hailo_platform import InferVStreams
        with self.network_group.activate(self.network_group.create_params()):
            with InferVStreams(self.network_group, self.input_vstream_params, self.output_vstream_params) as pipeline:
                while not self.stop_event.is_set():
                    try:
                        data_packet = self.mfcc_queue.get(timeout=1.0)
                        mfcc_input = data_packet["mfcc"]
                        
                        capture_time = data_packet["timestamp"]
                        audio_time_ms = data_packet.get("audio_time_ms", 0.0)
                        mfcc_time_ms = data_packet.get("mfcc_time_ms", 0.0)
                        
                        start_time = time.perf_counter()
                        
                        infer_results = pipeline.infer({self.input_name: mfcc_input})
                        det_output = infer_results[self.output_names[0]]
                        prob_cry = float(det_output[0][0])
                        
                        res = {"status": "Normal", "prob": prob_cry, "infer_time_ms": 0.0, "capture_time": capture_time, "audio_time_ms": audio_time_ms, "mfcc_time_ms": mfcc_time_ms}
                        if prob_cry > CRY_THRESHOLD:
                            cls_output = infer_results[self.output_names[1]]
                            best_idx = np.argmax(cls_output[0])
                            res.update({"status": "Crying", "diagnosis": CRY_CLASSES[best_idx], "diag_prob": float(cls_output[0][best_idx])})
                        
                        res["infer_time_ms"] = (time.perf_counter() - start_time) * 1000
                        self.output_queue.put(res)
                    except queue.Empty:
                        continue

    def _run_mock(self):
        while not self.stop_event.is_set():
            try:
                data_packet = self.mfcc_queue.get(timeout=1.0)
                capture_time = data_packet["timestamp"]
                audio_time_ms = data_packet.get("audio_time_ms", 0.0)
                mfcc_time_ms = data_packet.get("mfcc_time_ms", 0.0)
                
                time.sleep(0.02)
                self.output_queue.put({
                    "status": "Normal", 
                    "prob": np.random.uniform(0.1, 0.9), 
                    "infer_time_ms": 20.0,
                    "capture_time": capture_time,
                    "audio_time_ms": audio_time_ms,
                    "mfcc_time_ms": mfcc_time_ms
                })
            except queue.Empty:
                continue

    def run(self):
        if self.use_mock: self._run_mock()
        elif self.ext == ".tflite": self._run_litert()
        elif self.ext == ".hef": self._run_hailo()