import time
import logging
from collections import defaultdict
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

class AlertLevel:
    NONE = "none"
    CAUTION = "caution"
    CRITICAL = "critical"

class AlertManager:
    def __init__(self, critical_distance_m=5.0, caution_distance_m=8.0, cooldown_s=5):
        """
        Initialize alert manager
        
        Args:
            critical_distance_m: Distance threshold for critical alerts
            caution_distance_m: Distance threshold for caution alerts
            cooldown_s: Cooldown period between alerts for same object
        """
        self.critical_distance = critical_distance_m
        self.caution_distance = caution_distance_m
        self.cooldown = cooldown_s
        
        # Track last alert time per object
        self.last_alert_time = defaultdict(float)  # track_id -> timestamp
        self.last_alert_level = defaultdict(str)  # track_id -> alert_level
        
        # Global alert state
        self.current_alert_level = AlertLevel.NONE
        self.current_alerts = []  # List of active alerts
    
    def evaluate_alerts(self, detections_with_distance):
        """
        Evaluate detections and determine alert levels
        
        Args:
            detections_with_distance: List of dicts with distance and velocity
            
        Returns:
            {
                'alert_level': 'none'|'caution'|'critical',
                'alerts': [list of alert objects],
                'voice_alerts': [list of voice alert messages]
            }
        """
        current_time = time.time()
        alerts = []
        voice_alerts = []
        max_alert_level = AlertLevel.NONE
        
        for det in detections_with_distance:
            distance = det.get('distance')
            velocity = det.get('velocity')
            track_id = det.get('track_id')
            class_name = det.get('class_name')
            
            if distance is None:
                continue
            
            # Determine alert level
            alert_level = AlertLevel.NONE
            
            # Check distance thresholds
            if distance < self.critical_distance:
                alert_level = AlertLevel.CRITICAL
            elif distance < self.caution_distance:
                alert_level = AlertLevel.CAUTION
            
            # Adaptive escalation: check velocity (if approaching fast)
            if velocity is not None and velocity < -2.0:  # Approaching at >2 m/s
                if alert_level == AlertLevel.CAUTION:
                    alert_level = AlertLevel.CRITICAL
                elif alert_level == AlertLevel.NONE and distance < 10:
                    alert_level = AlertLevel.CAUTION
            
            # Create alert object
            if alert_level != AlertLevel.NONE:
                alert = {
                    'track_id': track_id,
                    'class_name': class_name,
                    'distance': distance,
                    'velocity': velocity,
                    'alert_level': alert_level,
                    'bbox': det['bbox_xyxy'],
                    'timestamp': datetime.now(timezone.utc).isoformat()
                }
                alerts.append(alert)
                
                # Update max alert level
                if alert_level == AlertLevel.CRITICAL:
                    max_alert_level = AlertLevel.CRITICAL
                elif alert_level == AlertLevel.CAUTION and max_alert_level != AlertLevel.CRITICAL:
                    max_alert_level = AlertLevel.CAUTION
                
                # Check if should trigger voice alert (with cooldown)
                should_alert = False
                last_time = self.last_alert_time.get(track_id, 0)
                last_level = self.last_alert_level.get(track_id, AlertLevel.NONE)
                
                # Alert if:
                # 1. Never alerted before
                # 2. Cooldown expired
                # 3. Alert level escalated
                if last_time == 0:
                    should_alert = True
                elif current_time - last_time > self.cooldown:
                    should_alert = True
                elif alert_level == AlertLevel.CRITICAL and last_level != AlertLevel.CRITICAL:
                    should_alert = True  # Escalation
                
                if should_alert:
                    # Generate voice message
                    if alert_level == AlertLevel.CRITICAL:
                        message = f"Warning! Collision risk: {class_name} at {distance:.1f} meters."
                    else:
                        message = f"Caution: {class_name} ahead."
                    
                    voice_alerts.append({
                        'message': message,
                        'alert_level': alert_level,
                        'track_id': track_id
                    })
                    
                    # Update last alert time
                    self.last_alert_time[track_id] = current_time
                    self.last_alert_level[track_id] = alert_level
        
        # Update global state
        self.current_alert_level = max_alert_level
        self.current_alerts = alerts
        
        return {
            'alert_level': max_alert_level,
            'alerts': alerts,
            'voice_alerts': voice_alerts
        }
    
    def update_thresholds(self, critical_distance_m=None, caution_distance_m=None, cooldown_s=None):
        """Update alert thresholds"""
        if critical_distance_m is not None:
            self.critical_distance = critical_distance_m
        if caution_distance_m is not None:
            self.caution_distance = caution_distance_m
        if cooldown_s is not None:
            self.cooldown = cooldown_s
    
    def clear_history(self):
        """Clear alert history"""
        self.last_alert_time.clear()
        self.last_alert_level.clear()
        self.current_alerts.clear()
        self.current_alert_level = AlertLevel.NONE
