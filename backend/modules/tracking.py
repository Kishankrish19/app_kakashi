import numpy as np
from collections import defaultdict
import logging

logger = logging.getLogger(__name__)

try:
    import supervision as sv
    SUPERVISION_AVAILABLE = True
except ImportError:
    SUPERVISION_AVAILABLE = False
    logger.warning("Supervision not available, using simple tracking")

class ObjectTracker:
    def __init__(self, tracker_type="bytetrack"):
        """
        Initialize object tracker
        
        Args:
            tracker_type: 'bytetrack' or 'simple'
        """
        self.tracker_type = tracker_type
        self.next_id = 0
        self.tracks = {}  # track_id -> {last_bbox, last_seen, velocity_history}
        self.max_disappeared = 30  # frames
        
        if tracker_type == "bytetrack" and SUPERVISION_AVAILABLE:
            try:
                self.byte_tracker = sv.ByteTrack()
                logger.info("ByteTrack initialized successfully")
            except Exception as e:
                logger.warning(f"ByteTrack init failed: {e}, falling back to simple tracking")
                self.tracker_type = "simple"
        else:
            self.tracker_type = "simple"
            logger.info("Using simple centroid tracking")
    
    def update(self, detections):
        """
        Update tracker with new detections
        
        Args:
            detections: List of detection dicts with bbox_xyxy
            
        Returns:
            List of tracked objects with IDs
        """
        if self.tracker_type == "bytetrack" and SUPERVISION_AVAILABLE:
            return self._update_bytetrack(detections)
        else:
            return self._update_simple(detections)
    
    def _update_bytetrack(self, detections):
        """
        Update using ByteTrack (supervision library)
        """
        if not detections:
            return []
        
        try:
            # Convert to supervision format
            xyxy = np.array([d['bbox_xyxy'] for d in detections])
            confidence = np.array([d['confidence'] for d in detections])
            class_id = np.array([d['class_id'] for d in detections])
            
            sv_detections = sv.Detections(
                xyxy=xyxy,
                confidence=confidence,
                class_id=class_id
            )
            
            # Update tracker
            tracked = self.byte_tracker.update_with_detections(sv_detections)
            
            # Add tracking IDs to detections
            tracked_detections = []
            for i, det in enumerate(detections):
                if i < len(tracked.tracker_id) and tracked.tracker_id[i] is not None:
                    det_copy = det.copy()
                    det_copy['track_id'] = int(tracked.tracker_id[i])
                    tracked_detections.append(det_copy)
            
            return tracked_detections
        except Exception as e:
            logger.error(f"ByteTrack update failed: {e}")
            return self._update_simple(detections)
    
    def _update_simple(self, detections):
        """
        Simple centroid-based tracking fallback
        """
        if not detections:
            # Age out old tracks
            to_remove = []
            for track_id, track in self.tracks.items():
                track['last_seen'] += 1
                if track['last_seen'] > self.max_disappeared:
                    to_remove.append(track_id)
            for track_id in to_remove:
                del self.tracks[track_id]
            return []
        
        # Compute centroids
        input_centroids = []
        for det in detections:
            bbox = det['bbox_xyxy']
            cx = (bbox[0] + bbox[2]) / 2
            cy = (bbox[1] + bbox[3]) / 2
            input_centroids.append([cx, cy])
        input_centroids = np.array(input_centroids)
        
        # Match with existing tracks
        tracked_detections = []
        
        if not self.tracks:
            # Initialize new tracks
            for i, det in enumerate(detections):
                det_copy = det.copy()
                det_copy['track_id'] = self.next_id
                self.tracks[self.next_id] = {
                    'centroid': input_centroids[i],
                    'last_seen': 0,
                    'bbox': det['bbox_xyxy']
                }
                self.next_id += 1
                tracked_detections.append(det_copy)
        else:
            # Match detections to tracks (simple nearest neighbor)
            track_ids = list(self.tracks.keys())
            track_centroids = np.array([self.tracks[tid]['centroid'] for tid in track_ids])
            
            used_detections = set()
            used_tracks = set()
            
            # Compute distances
            for i, input_c in enumerate(input_centroids):
                distances = np.linalg.norm(track_centroids - input_c, axis=1)
                min_idx = np.argmin(distances)
                min_dist = distances[min_idx]
                
                # Match if close enough (within 100 pixels)
                if min_dist < 100 and min_idx not in used_tracks:
                    track_id = track_ids[min_idx]
                    det_copy = detections[i].copy()
                    det_copy['track_id'] = track_id
                    tracked_detections.append(det_copy)
                    
                    # Update track
                    self.tracks[track_id]['centroid'] = input_centroids[i]
                    self.tracks[track_id]['last_seen'] = 0
                    self.tracks[track_id]['bbox'] = det_copy['bbox_xyxy']
                    
                    used_detections.add(i)
                    used_tracks.add(min_idx)
            
            # Create new tracks for unmatched detections
            for i, det in enumerate(detections):
                if i not in used_detections:
                    det_copy = det.copy()
                    det_copy['track_id'] = self.next_id
                    self.tracks[self.next_id] = {
                        'centroid': input_centroids[i],
                        'last_seen': 0,
                        'bbox': det['bbox_xyxy']
                    }
                    self.next_id += 1
                    tracked_detections.append(det_copy)
            
            # Age out unmatched tracks
            for i, track_id in enumerate(track_ids):
                if i not in used_tracks:
                    self.tracks[track_id]['last_seen'] += 1
            
            # Remove old tracks
            to_remove = [tid for tid, track in self.tracks.items() 
                        if track['last_seen'] > self.max_disappeared]
            for track_id in to_remove:
                del self.tracks[track_id]
        
        return tracked_detections
