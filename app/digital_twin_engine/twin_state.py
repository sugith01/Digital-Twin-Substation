# digital_twin_engine/twin_state.py

from dataclasses import dataclass, field
from typing import Dict, List
from enum import Enum
import json

class HealthStatus(Enum):
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    CRITICAL = "CRITICAL"
    FAILED = "FAILED"

class OperationalState(Enum):
    ENERGIZED = "ENERGIZED"
    DE_ENERGIZED = "DE-ENERGIZED"
    UNDER_MAINTENANCE = "UNDER_MAINTENANCE"
    FAULTED = "FAULTED"

@dataclass
class AssetTwinState:
    """Digital representation of a physical substation asset"""
    asset_id: str
    asset_type: str  # "transformer", "circuit_breaker", "busbar", etc.
    
    # Real-time physical parameters
    electrical_params: Dict = field(default_factory=dict)
    thermal_params: Dict = field(default_factory=dict)
    mechanical_params: Dict = field(default_factory=dict)
    
    # AI-derived insights
    health_status: HealthStatus = HealthStatus.HEALTHY
    operational_state: OperationalState = OperationalState.ENERGIZED
    anomaly_score: float = 0.0
    fault_probability: float = 0.0
    remaining_useful_life: int = 10000  # days
    
    # Historical tracking
    total_energized_hours: float = 0.0
    fault_history: List = field(default_factory=list)
    maintenance_log: List = field(default_factory=list)
    
    def update_from_sensor_data(self, sensor_data: Dict):
        """Update twin state from real-time measurements"""
        self.electrical_params.update({
            "voltage_R": sensor_data.get("V_400kV_R"),
            "voltage_Y": sensor_data.get("V_400kV_Y"),
            "voltage_B": sensor_data.get("V_400kV_B"),
            "current_R": sensor_data.get("I_400kV_R"),
            "power_MW": sensor_data.get("active_power_MW"),
            "frequency": sensor_data.get("frequency")
        })
        
        self.thermal_params.update({
            "oil_temp": sensor_data.get("transformer_oil_temp"),
            "winding_temp": sensor_data.get("winding_temp_R"),
            "ambient_temp": sensor_data.get("ambient_temp")
        })
        
    def update_from_ai_predictions(self, predictions: Dict):
        """Update twin state from ML model outputs"""
        self.anomaly_score = predictions.get("anomaly_score", 0.0)
        self.fault_probability = predictions.get("fault_probability", 0.0)
        self.remaining_useful_life = predictions.get("RUL_days", 10000)
        
        # Derive health status
        if self.anomaly_score > 0.8 or self.fault_probability > 0.7:
            self.health_status = HealthStatus.CRITICAL
        elif self.anomaly_score > 0.5 or self.remaining_useful_life < 90:
            self.health_status = HealthStatus.DEGRADED
        else:
            self.health_status = HealthStatus.HEALTHY
            
    def simulate_what_if(self, scenario: Dict) -> Dict:
        """
        What-if analysis: "What happens if load increases by 20%?"
        """
        simulated_state = self.__dict__.copy()
        
        if scenario.get("load_increase_pct"):
            increase = scenario["load_increase_pct"] / 100
            simulated_state["electrical_params"]["current_R"] *= (1 + increase)
            
            # Recalculate thermal impact
            new_load_pct = simulated_state["electrical_params"]["current_R"] / 2000 * 100
            
            # IEEE thermal model
            simulated_oil_temp = (
                simulated_state["thermal_params"]["ambient_temp"] + 
                55 * (new_load_pct/100)**0.8
            )
            simulated_state["thermal_params"]["oil_temp"] = simulated_oil_temp
            
            # Check if this triggers alarms
            simulated_state["warnings"] = []
            if simulated_oil_temp > 95:
                simulated_state["warnings"].append("Oil temperature exceeds limit")
            if new_load_pct > 110:
                simulated_state["warnings"].append("Transformer overload")
                
        return simulated_state
    
    def to_json(self):
        """Serialize for API response"""
        return {
            "asset_id": self.asset_id,
            "asset_type": self.asset_type,
            "health_status": self.health_status.value,
            "operational_state": self.operational_state.value,
            "electrical": self.electrical_params,
            "thermal": self.thermal_params,
            "ai_insights": {
                "anomaly_score": round(self.anomaly_score, 3),
                "fault_probability": round(self.fault_probability, 3),
                "RUL_days": self.remaining_useful_life
            },
            "total_runtime_hours": round(self.total_energized_hours, 1)
        }