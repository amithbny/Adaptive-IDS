# aidrs/agents/monitoring_agent.py
import socket
import time
import json
import pandas as pd
from threading import Thread
from queue import Queue

class MonitoringAgent(Thread):
    def __init__(self, out_queue: Queue, host='127.0.0.1', port=65433):
        super().__init__(daemon=True)
        self.out_queue = out_queue
        self.host = host
        self.port = port
        self.client_socket = None 
 
    def run(self):
        """
        This is the main logic for the thread. It will be executed when 
        .start() is called on an instance of this class.
        """
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                # This option allows the socket to be reused faster, preventing some errors
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                
                s.bind((self.host, self.port))
                s.listen()
                print(f"🐍 MonitoringAgent listening on {self.host}:{self.port}...")
                
                # This line will wait until a connection is made from NS-3
                self.client_socket, addr = s.accept()
                with self.client_socket:
                    print(f"🔗 Connected by NS-3 at {addr}")
                    self.client_socket.settimeout(2.0)
                    buffer = ""
                    packet_batch = []
                    last_flush_time = time.time()
                    
                    while True:
                        try:
                            data = self.client_socket.recv(4096)
                            if not data:
                                break # Connection closed by NS-3
                            
                            buffer += data.decode('utf-8')
                            while '\n' in buffer:
                                line, buffer = buffer.split('\n', 1)
                                try:
                                    packet_data = json.loads(line)
                                    packet_batch.append(packet_data)
                                    
                                    if len(packet_batch) >= 10:
                                        self.out_queue.put(pd.DataFrame(packet_batch))
                                        packet_batch = []
                                        last_flush_time = time.time()
                                except json.JSONDecodeError as e:
                                    print(f"⚠️ JSON decode error: {e}")
                                    
                        except socket.timeout:
                            if packet_batch and (time.time() - last_flush_time) >= 2.0:
                                self.out_queue.put(pd.DataFrame(packet_batch))
                                packet_batch = []
                                last_flush_time = time.time()
                            continue
            
            # Flush any remaining packets when the connection closes
            if packet_batch:
                self.out_queue.put(pd.DataFrame(packet_batch))

        except OSError as e:
            print(f"MONITORING AGENT ERROR: {e}")
            print(f"This usually means port {self.port} is already in use by another program.")
            
        finally:
            # Always signal the end to the main thread so it doesn't wait forever
            self.out_queue.put(None)
            print("🔌 NS-3 disconnected or MonitoringAgent stopped.")