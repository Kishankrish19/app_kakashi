import logging
import random

logger = logging.getLogger(__name__)

class GPSManager:
    def __init__(self, simulated=True):
        self.simulated = simulated
        self.base_lat = 37.7749  # San Francisco default
        self.base_lon = -122.4194
        
        logger.info(f"GPS manager initialized (simulated={simulated})")
    
    def get_coordinates(self):
        """
        Get current GPS coordinates
        In simulation mode, returns slightly varying coordinates
        """
        if self.simulated:
            # Add small random variation to simulate movement
            lat = self.base_lat + random.uniform(-0.001, 0.001)
            lon = self.base_lon + random.uniform(-0.001, 0.001)
            return {
                'latitude': round(lat, 6),
                'longitude': round(lon, 6),
                'simulated': True
            }
        else:
            # Real GPS would be implemented here
            # Could use browser geolocation API passed from frontend
            return {
                'latitude': 0.0,
                'longitude': 0.0,
                'simulated': False,
                'error': 'Real GPS not implemented'
            }
    
    def set_base_location(self, lat, lon):
        """Set base location for simulation"""
        self.base_lat = lat
        self.base_lon = lon
        logger.info(f"Base location set to: {lat}, {lon}")
