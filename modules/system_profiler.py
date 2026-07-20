import threading
import time
import psutil
import os
import numpy as np
import logging
import csv
from datetime import datetime

class SystemProfilerThread(threading.Thread):
    def __init__(self, stop_event, interval=0.1, log_file="system_metrics.csv"):
        super().__init__(name="ProfilerThread")
        self.stop_event = stop_event
        self.interval = interval
        self.process = psutil.Process(os.getpid())
        self.log_file = log_file
        
        self.cpu_history = []
        self.ram_history = []
        self.temp_history = []
        self.sample_count = 0  
        
        with open(self.log_file, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["Timestamp", "CPU_Percent", "RAM_MB", "Temp_C"])

    def get_temperature(self):
        try:
            with open("/sys/class/thermal/thermal_zone0/temp", "r") as f:
                return float(f.read()) / 1000.0
        except Exception:
            return 0.0

    def run(self):
        logging.info(f"[PROFILER] Starting profiler... Data will be saved to: {self.log_file}")
        self.process.cpu_percent() 
        
        with open(self.log_file, mode='a', newline='') as f:
            writer = csv.writer(f)
            
            while not self.stop_event.is_set():
                ram_mb = self.process.memory_info().rss / (1024 * 1024)
                cpu = self.process.cpu_percent(interval=None)
                temp = self.get_temperature()
                
                self.ram_history.append(ram_mb)
                self.cpu_history.append(cpu)
                if temp > 0:
                    self.temp_history.append(temp)
                
                self.sample_count += 1
                timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
                
                writer.writerow([timestamp, f"{cpu:.2f}", f"{ram_mb:.2f}", f"{temp:.2f}"])
                f.flush()  
                
                time.sleep(self.interval)

    def print_report(self):
        if not self.cpu_history:
            return
        logging.info("\n" + "="*50)
        logging.info("[SUMMARY] System performance report")
        logging.info("="*50)
        logging.info(f"Total collected samples (system): {self.sample_count} samples")
        logging.info(f"RAM:  P50 = {np.percentile(self.ram_history, 50):.2f} MB | Peak = {np.max(self.ram_history):.2f} MB")
        logging.info(f"CPU:  P50 = {np.percentile(self.cpu_history, 50):.2f}% | Peak = {np.max(self.cpu_history):.2f}%")
        
        if self.temp_history:
            logging.info(f"Temperature: Max = {np.max(self.temp_history):.2f} °C")