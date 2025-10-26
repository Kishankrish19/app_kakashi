import csv
import json
import logging
from pathlib import Path
from datetime import datetime, timezone
import os

logger = logging.getLogger(__name__)

class EventLogger:
    def __init__(self, log_dir='logs'):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        self.csv_file = self.log_dir / 'events.csv'
        self.recordings_dir = self.log_dir / 'recordings'
        self.recordings_dir.mkdir(exist_ok=True)
        
        # Initialize CSV if it doesn't exist
        if not self.csv_file.exists():
            self._initialize_csv()
        
        logger.info(f"Event logger initialized: {self.log_dir}")
    
    def _initialize_csv(self):
        """Create CSV with headers"""
        with open(self.csv_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'timestamp',
                'class_name',
                'confidence',
                'distance_m',
                'velocity_ms',
                'alert_level',
                'latitude',
                'longitude',
                'camera_source',
                'track_id'
            ])
    
    def log_event(self, event_data):
        """
        Log an event to CSV
        event_data: dict with keys matching CSV headers
        """
        try:
            with open(self.csv_file, 'a', newline='') as f:
                writer = csv.writer(f)
                writer.writerow([
                    event_data.get('timestamp', datetime.now(timezone.utc).isoformat()),
                    event_data.get('class_name', ''),
                    event_data.get('confidence', 0),
                    event_data.get('distance', 0),
                    event_data.get('velocity', 0),
                    event_data.get('alert_level', 'none'),
                    event_data.get('latitude', 0),
                    event_data.get('longitude', 0),
                    event_data.get('camera_source', 'unknown'),
                    event_data.get('track_id', -1)
                ])
            logger.debug(f"Event logged: {event_data.get('class_name')} - {event_data.get('alert_level')}")
        except Exception as e:
            logger.error(f"Failed to log event: {e}")
    
    def get_events(self, limit=100):
        """Read recent events from CSV"""
        try:
            events = []
            with open(self.csv_file, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    events.append(row)
            
            # Return last N events
            return events[-limit:]
        except Exception as e:
            logger.error(f"Failed to read events: {e}")
            return []
    
    def export_events_csv(self):
        """Return path to CSV file for download"""
        return str(self.csv_file)
