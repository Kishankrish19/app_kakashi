import numpy as np
from collections import defaultdict
import supervision as sv
import logging

logger = logging.getLogger(__name__)

class ObjectTracker:
    def __init__(self, tracker_type='bytetrack'):
        self.tracker_type = tracker_type
        
        if tracker_type == 'bytetrack':
            self.tracker = sv.ByteTrack()
        else:
            # Fallback to ByteTrack
            self.tracker = sv.ByteTrack()
        
        # Store track history for velocity calculation
        self.track_history = defaultdict(list)
        
        logger.info(f"Initialized {tracker_type} tracker")
    
    def update(self, detections, frame_width, frame_height):
        """
        Update tracker with new detections
        Returns: detections with track_id added
        """
        if not detections:
            return []
        
        try:
            # Convert detections to supervision format
            xyxy = np.array([d['bbox'] for d in detections])
            confidence = np.array([d['confidence'] for d in detections])
            class_id = np.array([d['class_id'] for d in detections])
            
            # Create Detection object
            sv_detections = sv.Detections(
                xyxy=xyxy,
                confidence=confidence,
                class_id=class_id
            )
            
            # Update tracker
            tracked = self.tracker.update_with_detections(sv_detections)
            
            # Add track_id to original detections
            for i, det in enumerate(detections):
                if i < len(tracked.tracker_id):
                    track_id = int(tracked.tracker_id[i])
                    det['track_id'] = track_id
                    
                    # Store position for velocity calculation
                    bbox = det['bbox']
                    center_x = (bbox[0] + bbox[2]) / 2
                    center_y = (bbox[1] + bbox[3]) / 2
                    
                    self.track_history[track_id].append({
                        'center': (center_x, center_y),
                        'bbox': bbox,
                        'timestamp': None  # Will be set by caller
                    })
                    
                    # Keep only last 30 positions
                    if len(self.track_history[track_id]) > 30:
                        self.track_history[track_id].pop(0)
                else:
                    det['track_id'] = -1
            
            return detections
        
        except Exception as e:
            logger.error(f"Tracking error: {e}")
            # Return detections without tracking
            for det in detections:
                det['track_id'] = -1
            return detections
    
    def get_track_history(self, track_id):
        """Get position history for a track"""
        return self.track_history.get(track_id, [])
    
    def reset(self):
        """Reset tracker state"""
        self.track_history.clear()
        if hasattr(self.tracker, 'reset'):
            self.tracker.reset()
