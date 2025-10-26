import time
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)

class AlertSystem:
    def __init__(self, critical_distance=5.0, caution_distance=8.0, cooldown_seconds=5):
        self.critical_distance = critical_distance
        self.caution_distance = caution_distance
        self.cooldown_seconds = cooldown_seconds
        
        # Track last alert time per object to prevent spam
        self.last_alert_time = defaultdict(float)
        
        # Alert history
        self.alert_history = []
        
        logger.info(f"Alert system initialized: critical={critical_distance}m, caution={caution_distance}m")
    
    def evaluate_alert(self, track_id, class_name, distance, velocity=None):
        """
        Evaluate if an alert should be triggered
        Returns: dict with alert info or None
        """
        if distance is None:
            return None
        
        current_time = time.time()
        alert_key = f"{track_id}_{class_name}"
        
        # Check cooldown
        if current_time - self.last_alert_time[alert_key] < self.cooldown_seconds:
            return None
        
        alert_level = None
        message = ""
        
        # Determine alert level
        if distance < self.critical_distance:
            alert_level = 'critical'
            message = f"Warning! Collision risk: {class_name} at {distance} meters"
        elif distance < self.caution_distance:
            alert_level = 'caution'
            message = f"Caution: {class_name} ahead at {distance} meters"
        
        # Adaptive escalation: fast approaching objects
        if velocity and velocity > 5.0 and distance < self.caution_distance * 1.5:
            alert_level = 'critical'
            message = f"Warning! Fast approaching {class_name} at {distance}m, {velocity}m/s"
        
        if alert_level:
            self.last_alert_time[alert_key] = current_time
            
            alert = {
                'level': alert_level,
                'message': message,
                'class_name': class_name,
                'distance': distance,
                'velocity': velocity,
                'track_id': track_id,
                'timestamp': current_time
            }
            
            self.alert_history.append(alert)
            
            # Keep only last 100 alerts
            if len(self.alert_history) > 100:
                self.alert_history.pop(0)
            
            return alert
        
        return None
    
    def get_current_alert_level(self, detections_with_distance):
        """
        Get overall alert level based on all current detections
        """
        max_level = 'none'
        
        for det in detections_with_distance:
            distance = det.get('distance')
            if distance:
                if distance < self.critical_distance:
                    return 'critical'
                elif distance < self.caution_distance and max_level != 'critical':
                    max_level = 'caution'
        
        return max_level
    
    def update_thresholds(self, critical=None, caution=None, cooldown=None):
        """Update alert thresholds"""
        if critical is not None:
            self.critical_distance = critical
        if caution is not None:
            self.caution_distance = caution
        if cooldown is not None:
            self.cooldown_seconds = cooldown
        
        logger.info(f"Thresholds updated: critical={self.critical_distance}m, caution={self.caution_distance}m, cooldown={self.cooldown_seconds}s")
    
    def get_alert_history(self, limit=50):
        """Get recent alert history"""
        return self.alert_history[-limit:]
