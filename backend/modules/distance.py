import numpy as np
import logging
from collections import defaultdict
import time

logger = logging.getLogger(__name__)

class DistanceEstimator:
    def __init__(self, focal_length_px=1200, class_heights_m=None):
        self.focal_length_px = focal_length_px
        
        # Default real-world heights for common classes
        self.class_heights_m = class_heights_m or {
            'person': 1.7,
            'car': 1.5,
            'truck': 3.0,
            'bus': 3.0,
            'motorcycle': 1.2,
            'bicycle': 1.5
        }
        
        # Store previous positions and timestamps for velocity
        self.prev_positions = {}
        self.prev_timestamps = {}
        
        logger.info(f"Distance estimator initialized with focal_length={focal_length_px}px")
    
    def estimate_distance(self, bbox, class_name):
        """
        Estimate distance using pinhole camera model
        distance = (real_height * focal_length) / pixel_height
        """
        x1, y1, x2, y2 = bbox
        bbox_height_px = y2 - y1
        
        if bbox_height_px <= 0:
            return None
        
        # Get real-world height for this class
        real_height_m = self.class_heights_m.get(class_name, 1.5)
        
        # Calculate distance
        distance_m = (real_height_m * self.focal_length_px) / bbox_height_px
        
        return round(distance_m, 1)
    
    def estimate_velocity(self, track_id, current_position, current_distance, fps=20):
        """
        Estimate velocity in m/s using position change over time
        """
        current_time = time.time()
        
        if track_id not in self.prev_positions:
            self.prev_positions[track_id] = current_position
            self.prev_timestamps[track_id] = current_time
            return 0.0
        
        # Calculate time delta
        time_delta = current_time - self.prev_timestamps[track_id]
        
        if time_delta < 0.1:  # Too small time difference
            return 0.0
        
        # Calculate pixel distance moved
        prev_pos = self.prev_positions[track_id]
        pixel_distance = np.sqrt(
            (current_position[0] - prev_pos[0])**2 + 
            (current_position[1] - prev_pos[1])**2
        )
        
        # Approximate: assume similar depth, convert pixel movement to meters
        # This is rough: pixel_to_meter_ratio ≈ distance / focal_length
        if current_distance and current_distance > 0:
            pixel_to_meter = current_distance / self.focal_length_px
            distance_moved_m = pixel_distance * pixel_to_meter
            velocity_ms = distance_moved_m / time_delta
        else:
            velocity_ms = 0.0
        
        # Update history
        self.prev_positions[track_id] = current_position
        self.prev_timestamps[track_id] = current_time
        
        # Smooth out jitter
        return round(velocity_ms, 2)
    
    def update_focal_length(self, new_focal_length):
        """Update focal length parameter"""
        self.focal_length_px = new_focal_length
        logger.info(f"Focal length updated to {new_focal_length}px")
    
    def update_class_heights(self, class_heights):
        """Update real-world class heights"""
        self.class_heights_m.update(class_heights)
        logger.info(f"Class heights updated: {class_heights}")
