class DigitalTwinSynchronizer:
    """
    Maintains synchronization between:
    1. Physical substation (sensor data)
    2. Digital twin (state model)
    3. AI predictions (anomaly, fault, maintenance)
    """
    
    def __init__(self):
        self.twins = {}  # asset_id → AssetTwinState
        self.sync_interval = 1  # seconds (aligned with PMU sampling)
        
    def register_asset(self, asset_id: str, asset_type: str):
        """Create a digital twin for a physical asset"""
        self.twins[asset_id] = AssetTwinState(asset_id, asset_type)
        
    def sync_from_sensors(self, sensor_stream: Dict):
        """Update all twins from incoming sensor data"""
        for asset_id, twin in self.twins.items():
            relevant_data = self._filter_for_asset(sensor_stream, asset_id)
            twin.update_from_sensor_data(relevant_data)
            
    def sync_from_ai_engine(self, ai_predictions: Dict):
        """Update twins with AI-derived insights"""
        for asset_id, predictions in ai_predictions.items():
            if asset_id in self.twins:
                self.twins[asset_id].update_from_ai_predictions(predictions)
                
    def get_substation_overview(self) -> Dict:
        """Aggregate view of entire substation health"""
        return {
            "total_assets": len(self.twins),
            "healthy": sum(1 for t in self.twins.values() 
                          if t.health_status == HealthStatus.HEALTHY),
            "degraded": sum(1 for t in self.twins.values() 
                           if t.health_status == HealthStatus.DEGRADED),
            "critical": sum(1 for t in self.twins.values() 
                           if t.health_status == HealthStatus.CRITICAL),
            "assets": {k: v.to_json() for k, v in self.twins.items()}
        }