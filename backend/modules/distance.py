import numpy as np
from collections import defaultdict
import time
import logging

logger = logging.getLogger(__name__)

class DistanceEstimator:
    def __init__(self, focal_length_px=1200, class_heights_m=None):
        """
        Initialize distance estimator using pinhole camera model
        
        Args:
            focal_length_px: Camera focal length in pixels
            class_heights_m: Dict of real-world heights per class
        """
        self.focal_length = focal_length_px
        self.class_heights = class_heights_m or {
            'person': 1.7,
            'car': 1.5,
            'truck': 3.0,
            'bus': 3.0,
            'motorcycle': 1.2,
            'bicycle': 1.5
        }
        
        # Track positions for velocity calculation
        self.position_history = defaultdict(list)  # track_id -> [(time, x, y, distance)]
        self.max_history = 10  # Keep last N positions
    
    def estimate_distance(self, detection):
        """
        Estimate distance using pinhole model:
        distance = (real_height * focal_length) / pixel_height
        
        Args:
            detection: Detection dict with bbox_xyxy and class_name
            
        Returns:
            distance in meters (or None if can't estimate)
        """
        class_name = detection['class_name']
        bbox = detection['bbox_xyxy']
        
        # Get real-world height for this class
        real_height = self.class_heights.get(class_name)
        if real_height is None:
            return None
        
        # Get pixel height from bbox
        pixel_height = bbox[3] - bbox[1]  # y2 - y1
        
        if pixel_height <= 0:
            return None
        
        # Calculate distance
        distance = (real_height * self.focal_length) / pixel_height
        
        return distance
    
    def estimate_velocity(self, detection, distance, current_time=None):
        """
        Estimate velocity based on position change over time
        
        Args:
            detection: Detection dict with track_id and bbox_xyxy
            distance: Current estimated distance
            current_time: Current timestamp (or None to use time.time())
            
        Returns:
            velocity in m/s (or None if not enough history)
        """
        if 'track_id' not in detection or distance is None:
            return None
        
        track_id = detection['track_id']
        bbox = detection['bbox_xyxy']
        
        # Get centroid
        cx = (bbox[0] + bbox[2]) / 2
        cy = (bbox[1] + bbox[3]) / 2
        
        if current_time is None:
            current_time = time.time()
        
        # Add to history
        self.position_history[track_id].append((current_time, cx, cy, distance))
        
        # Keep only recent history
        if len(self.position_history[track_id]) > self.max_history:
            self.position_history[track_id] = self.position_history[track_id][-self.max_history:]
        
        # Need at least 2 points
        history = self.position_history[track_id]
        if len(history) < 2:
            return None
        
        # Calculate velocity using last N frames
        velocities = []
        for i in range(1, min(5, len(history))):
            t1, x1, y1, d1 = history[-i-1]
            t2, x2, y2, d2 = history[-i]
            
            dt = t2 - t1
            if dt <= 0:
                continue
            
            # Distance delta (negative if approaching)
            dd = d2 - d1
            
            # Velocity (m/s)
            vel = dd / dt
            velocities.append(vel)
        
        if not velocities:
            return None
        
        # Average velocity (smooth)
        avg_velocity = np.mean(velocities)
        return avg_velocity
    
    def update_focal_length(self, focal_length_px):
        """Update focal length"""
        self.focal_length = focal_length_px
    
    def update_class_heights(self, class_heights_m):
        """Update class heights dictionary"""
        self.class_heights.update(class_heights_m)
    
    def clear_history(self, track_id=None):
        """Clear position history for a track or all tracks"""
        if track_id is not None:
            if track_id in self.position_history:
                del self.position_history[track_id]
        else:
            self.position_history.clear()
