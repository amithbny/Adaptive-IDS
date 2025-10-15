# aidrs/main.py
import os
from queue import Queue
from aidrs.agents.monitoring_agent import MonitoringAgent
from aidrs.agents.detection_agent import DetectionAgent
from aidrs.agents.response_agent import ResponseAgent
from aidrs.config import TEST_FILE, MODEL_PATH, SCALER_PATH

def main():
    q = Queue()
    response = ResponseAgent()
    detector = DetectionAgent(
        MODEL_PATH, 
        SCALER_PATH, 
        response_callback=response.apply_response 
    )
    uncertain_log_path = detector.uncertain_log_path
    monitor = MonitoringAgent(TEST_FILE, q, sleep_ms=2)
    
    # --- 2. Start the Monitoring Thread ---
    monitor.start()
    print("Monitoring Agent started. Streaming traffic data...")

    # --- 3. Main Processing Loop ---
    while True:
        batch_df = q.get()
        # End of stream signal
        if batch_df is None:
            print("End of data stream.")
            break
        
        # Pass the data row to the detector for analysis
        detector.handle_batch(batch_df)
        
        # Check the log file size instead of the buffer length ---
        try:
            with open(uncertain_log_path, 'r') as f:
                num_uncertain_samples = sum(1 for line in f)
        except FileNotFoundError:
            num_uncertain_samples = 0
            
        if num_uncertain_samples >= 128:
            print(f"\n🧠 {num_uncertain_samples} new patterns collected. Triggering model adaptation...")
            
            # 1. Load the samples from the log file
            samples_to_train = detector.load_uncertain_samples_from_log()
            
            # 2. Expand and train
            detector.expand_network(k_new_nodes=10)
            detector.incremental_train(samples_to_train)
            
            # 3. Clear the log by deleting the file
            os.remove(uncertain_log_path)
            
            print("✅ Adaptation complete. Log cleared.\n")
    # Wait for the monitoring thread to finish
    monitor.join()

if __name__ == "__main__":
    main()