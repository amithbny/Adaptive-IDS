# app.py
import threading
import queue
import time
import json
import csv
import io
import os
from flask import Flask, render_template, Response, request

from aidrs.agents.monitoring_agent import MonitoringAgent 
from aidrs.agents.detection_agent import DetectionAgent 
from aidrs.agents.response_agent import ResponseAgent
from aidrs.config import MODEL_PATH, SCALER_PATH, LOG_DIR, ADAPTATION_THRESHOLD

# --- Global variables for managing the IDS thread and communication ---
IDS_THREAD = None
STOP_EVENT = threading.Event()
LOG_QUEUE = queue.Queue() # UI logs are sent here
PACKET_QUEUE = queue.Queue() # NS3-Agent sends packets here

app = Flask(__name__, template_folder='frontend/templates', static_folder='frontend/static')

def ids_worker():
    """The main function for the IDS, runs in a background thread."""
    try:
        # 1. Initialize all agents
        response_agent = ResponseAgent(log_queue=LOG_QUEUE)
        detection_agent = DetectionAgent(MODEL_PATH, SCALER_PATH, response_callback=response_agent.apply_response)
        ns3_listener = MonitoringAgent(PACKET_QUEUE)
        
        # 2. Start the listener thread to wait for NS-3
        ns3_listener.start()

        print("IDS Worker: Waiting for NS-3 connection...")
        # Wait until the listener accepts a connection from the simulation
        while ns3_listener.client_socket is None and not STOP_EVENT.is_set():
            time.sleep(0.5)

        if STOP_EVENT.is_set():
            print("IDS Worker: Shutdown signal received before connection.")
            return

        # 3. Once connected, give the response agent the socket to send BLOCK commands
        print("IDS Worker: NS-3 connected. Relaying connection to ResponseAgent.")
        response_agent.set_client_socket(ns3_listener.client_socket)
        
        uncertain_log_path = LOG_DIR / "uncertain_samples.jsonl"

        # 4. Main processing loop
        while not STOP_EVENT.is_set():
            try:
                # Get a batch of packets from the listener
                batch_df = PACKET_QUEUE.get(timeout=1)
                if batch_df is None: # Listener sends None when connection ends
                    break
                
                # Pass the batch to the brain for detection
                detection_agent.handle_batch(batch_df)

                # --- Automatic Adaptation Logic ---
                # Check if enough uncertain samples have been collected
                try:
                    with open(uncertain_log_path, 'r') as f:
                        num_uncertain = sum(1 for _ in f)
                except FileNotFoundError:
                    num_uncertain = 0
                
                # If threshold is met, trigger model adaptation
                if num_uncertain >= ADAPTATION_THRESHOLD:
                    LOG_QUEUE.put(json.dumps({"type": "system", "message": f"🧠 {num_uncertain} new patterns collected. Triggering model adaptation..."}))
                    
                    samples_to_train = detection_agent.load_uncertain_samples_from_log()
                    detection_agent.expand_network() # Grow the network
                    detection_agent.incremental_train(samples_to_train) # Retrain on new samples
                    
                    os.remove(uncertain_log_path) # Clear the log for the next cycle
                    LOG_QUEUE.put(json.dumps({"type": "system", "message": "✅ Adaptation complete. Log cleared."}))

            except queue.Empty:
                # This is normal; it just means no packets arrived in the last second
                continue
    
    except Exception as e:
        error_msg = f"IDS Worker Error: {e}"
        print(error_msg)
        LOG_QUEUE.put(json.dumps({"type": "system", "message": error_msg}))
    finally:
        print("IDS Worker: Thread finished.")
        LOG_QUEUE.put(json.dumps({"type": "system", "message": "--- IDS Process Stopped ---"}))


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/start', methods=['POST'])
def start_script():
    global IDS_THREAD, STOP_EVENT
    if IDS_THREAD is None or not IDS_THREAD.is_alive():
        STOP_EVENT.clear()
        IDS_THREAD = threading.Thread(target=ids_worker, daemon=True)
        IDS_THREAD.start()
        return {"status": "success", "message": "IDS process started."}
    return {"status": "error", "message": "Process is already running."}

@app.route('/stop', methods=['POST'])
def stop_script():
    global IDS_THREAD, STOP_EVENT
    if IDS_THREAD and IDS_THREAD.is_alive():
        STOP_EVENT.set()
        IDS_THREAD.join(timeout=5) # Wait for the thread to finish gracefully
        IDS_THREAD = None
        return {"status": "success", "message": "IDS process stopped."}
    return {"status": "error", "message": "No process is running."}

# --- NEW: Endpoint to get the current status of the IDS ---
@app.route('/status')
def status():
    """Provides the current state of the IDS thread to the frontend."""
    if IDS_THREAD and IDS_THREAD.is_alive():
        return {"status": "RUNNING"}
    else:
        return {"status": "STOPPED"}

@app.route('/stream-logs')
def stream_logs():
    """Streams logs from the backend to the frontend in real-time."""
    def generate():
        while True:
            log_json = LOG_QUEUE.get() # This will wait until a log is available
            yield f"data: {log_json}\n\n"
    return Response(generate(), mimetype='text/event-stream')

@app.route('/download-report')
def download_report():
    """Downloads the full response log as a CSV file."""
    log_file_path = LOG_DIR / "response_log.jsonl"
    try:
        with open(log_file_path, 'r') as f:
            data = [json.loads(line) for line in f]

        if not data:
            return "No data to download.", 404

        # --- REFINED: More robust CSV header generation ---
        # Gathers all unique keys from all log entries to create a full header
        all_keys = set()
        for item in data:
            all_keys.update(item.keys())
        fieldnames = sorted(list(all_keys))

        output = io.StringIO()
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(data)
        
        return Response(
            output.getvalue(),
            mimetype="text/csv",
            headers={"Content-disposition": f"attachment; filename=ids_report_{int(time.time())}.csv"}
        )
    except (FileNotFoundError, IndexError):
        return "Log file not found or is empty.", 404

if __name__ == '__main__':
    print("🚀 Starting Adaptive IDS Web Interface...")
    print("📊 Access the dashboard at: http://localhost:5000")
    print("⏹️  Press Ctrl+C to stop the server")
    app.run(debug=True, threaded=True, use_reloader=False, host='0.0.0.0', port=5000)