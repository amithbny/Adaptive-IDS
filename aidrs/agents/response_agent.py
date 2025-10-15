import json
from aidrs.config import ATTACK_THRESHOLD, LOG_DIR

class ResponseAgent:
    def __init__(self, log_queue, log_path=None):
        self.log_queue = log_queue # Queue for sending logs to the UI
        self.ip_counts = {}
        self.blocked_ips = set()  # Track blocked IPs locally
        self.client_socket = None
        self.log_file_path = log_path or LOG_DIR / "response_log.jsonl"
        self.block_log_path = LOG_DIR / "block_actions.jsonl"
        
        # Create log directory if it doesn't exist
        LOG_DIR.mkdir(exist_ok=True)
 
    def set_client_socket(self, client_socket):
        self.client_socket = client_socket

    def is_blocked(self, ip):
        """Check if an IP is already blocked"""
        return ip in self.blocked_ips

    def apply_response(self, row, score, true_label): 
        src = row.get("src_ip", "unknown")
        
        # If IP is already blocked, skip processing
        if self.is_blocked(src):
            return "BLOCKED"  # Already blocked, no action needed

        action = "NORMAL"
        block_action_taken = False

        if score < ATTACK_THRESHOLD:
            action = "NORMAL"
        elif score < 0.9:
            action = "ALERT"
        else:
            self.ip_counts[src] = self.ip_counts.get(src, 0) + 1
            
            # BLOCK if threshold reached (3 high-confidence attacks)
            if self.ip_counts[src] >= 3:
                action = "BLOCK"
                block_action_taken = True
                
                # Immediately add to blocked IPs set
                self.blocked_ips.add(src)
                
                # Send BLOCK command to NS-3
                if self.client_socket:
                    try:
                        command = {"command": "BLOCK", "ip": src}
                        self.client_socket.sendall((json.dumps(command) + '\n').encode('utf-8'))
                        
                        # Log the block action
                        block_log_entry = {
                            "timestamp": self._get_current_timestamp(),
                            "ip": src,
                            "score": round(float(score), 4),
                            "trigger_count": self.ip_counts[src],
                            "command_sent": command,
                            "type": "block_action"
                        }
                        with open(self.block_log_path, 'a') as f:
                            f.write(json.dumps(block_log_entry) + '\n')
                            
                        print(f"BLOCK command sent for IP: {src} (Score: {score:.4f}, Count: {self.ip_counts[src]})")
                        
                    except Exception as e:
                        error_msg = f"Error sending BLOCK command to NS-3: {e}"
                        print(error_msg)
                        error_log_entry = {
                            "timestamp": self._get_current_timestamp(),
                            "type": "block_error",
                            "ip": src,
                            "error": str(e)
                        }
                        with open(self.block_log_path, 'a') as f:
                            f.write(json.dumps(error_log_entry) + '\n')
            else:
                action = "ALERT"  # High confidence but not enough counts yet
        
        true_label_str = "ATTACK" if true_label == 1 else "NORMAL"

        output_data = {
            "timestamp": self._get_current_timestamp(),
            "ip": src,
            "score": round(float(score), 4),
            "action": action,
            "true_label": true_label_str,
            "block_trigger_count": self.ip_counts.get(src, 0) if action == "BLOCK" else 0,
            "type": "detection_log"
        }

        # Send to the UI via the queue
        self.log_queue.put(json.dumps(output_data))

        # Write to the main response log file
        with open(self.log_file_path, 'a') as f:
            f.write(json.dumps(output_data) + '\n')
            
        # Log additional info for blocking actions
        if block_action_taken:
            block_summary = {
                "timestamp": self._get_current_timestamp(),
                "type": "block_summary",
                "ip": src,
                "final_score": round(float(score), 4),
                "total_trigger_count": self.ip_counts[src],
                "message": f"IP {src} blocked after {self.ip_counts[src]} high-confidence detections"
            }
            with open(self.log_file_path, 'a') as f: 
                f.write(json.dumps(block_summary) + '\n')
            self.log_queue.put(json.dumps(block_summary))
            
        return action

    def _get_current_timestamp(self):
        import time
        return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    
    def get_block_statistics(self):
        """Returns statistics about blocking actions"""
        try:
            blocked_ips = list(self.blocked_ips)
            total_blocks = len(blocked_ips)
            return {
                "total_blocked_ips": total_blocks,
                "blocked_ips": blocked_ips,
                "ip_counts": self.ip_counts
            }
        except Exception as e:
            return {"error": f"Could not retrieve block statistics: {e}"}
    
    def clear_block_list(self):
        """Clears the internal block counter (use with caution)"""
        self.ip_counts.clear()
        self.blocked_ips.clear()
        print("🧹 Block list cleared")
        