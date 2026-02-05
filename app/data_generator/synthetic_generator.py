# data_generator/synthetic_generator.py

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, Optional, List
from dataclasses import dataclass

@dataclass
class SubstationConfig:
    """IEC 61850 compliant configuration"""
    voltage_level: int = 400  # kV
    rated_current: int = 2000  # A
    transformer_capacity: int = 315  # MVA
    base_frequency: float = 50.0  # Hz
    num_feeders: int = 6

class PhysicsBasedGenerator:
    """
    Generates substation data following electrical power system equations:
    - P = √3 × V × I × cos(φ)
    - Transformer thermal model: IEEE C57.91
    - Load flow: Newton-Raphson approximation
    """
    
    def __init__(self, config: SubstationConfig):
        self.config = config
        self.timestamp = datetime.now()
        self.state_vector = self._initialize_state()
        
    def _initialize_state(self) -> Dict:
        """Initialize realistic operating point"""
        base_load = np.random.uniform(0.6, 0.8)  # 60-80% loading
        
        return {
            "V_primary": self.config.voltage_level * np.random.uniform(0.98, 1.02),
            "V_secondary": 220 * np.random.uniform(0.97, 1.03),
            "I_primary": self.config.rated_current * base_load,
            "I_secondary": self.config.rated_current * base_load * (400/220),
            "frequency": 50.0 + np.random.normal(0, 0.05),
            "power_factor": np.random.uniform(0.88, 0.94),
            "transformer_oil_temp": 45 + np.random.normal(0, 2),
            "winding_temp": 65 + np.random.normal(0, 3),
            "ambient_temp": 30 + np.random.normal(0, 5),
            "tap_position": 0,  # OLTC neutral position
        }
    
    def generate_normal_operation(self, duration_hours: int = 24, 
                                   sampling_rate: int = 1) -> pd.DataFrame:
        """
        Generate time-series data for normal operation
        Sampling rate: 1 sec (aligned with PMU data rates)
        """
        samples = duration_hours * 3600 * sampling_rate
        data = []
        
        for i in range(samples):
            # Diurnal load pattern (realistic grid behavior)
            hour = (i // 3600) % 24
            load_factor = self._get_load_profile(hour)
            
            # Physics-based calculations
            V1 = self.state_vector["V_primary"]
            I1 = self.config.rated_current * load_factor
            pf = self.state_vector["power_factor"]
            
            P = np.sqrt(3) * V1 * I1 * pf / 1000  # MW
            Q = P * np.tan(np.arccos(pf))  # MVAR
            
            # Transformer thermal dynamics (IEEE C57.91)
            load_pct = (I1 / self.config.rated_current) * 100
            oil_temp = self._calculate_oil_temperature(load_pct, 
                                                       self.state_vector["ambient_temp"])
            winding_temp = oil_temp + (load_pct/100)**2 * 25  # Hotspot gradient
            
            # Add measurement noise (IEDs have 0.2-0.5% accuracy)
            noise_factor = np.random.normal(1.0, 0.003)
            
            record = {
                "timestamp": self.timestamp + timedelta(seconds=i),
                "V_400kV_R": V1 * noise_factor,
                "V_400kV_Y": V1 * noise_factor * np.random.uniform(0.998, 1.002),
                "V_400kV_B": V1 * noise_factor * np.random.uniform(0.998, 1.002),
                "V_220kV_R": 220 * noise_factor,
                "I_400kV_R": I1 * noise_factor,
                "I_400kV_Y": I1 * noise_factor * np.random.uniform(0.995, 1.005),
                "I_400kV_B": I1 * noise_factor * np.random.uniform(0.995, 1.005),
                "frequency": 50.0 + np.random.normal(0, 0.03),
                "active_power_MW": P * noise_factor,
                "reactive_power_MVAR": Q * noise_factor,
                "power_factor": pf,
                "transformer_oil_temp": oil_temp + np.random.normal(0, 0.5),
                "winding_temp_R": winding_temp + np.random.normal(0, 1),
                "winding_temp_Y": winding_temp + np.random.normal(0, 1),
                "winding_temp_B": winding_temp + np.random.normal(0, 1),
                "busbar_temp": 35 + np.random.normal(0, 2),
                "SF6_pressure": 6.5 + np.random.normal(0, 0.1),  # bar (CB)
                "CB_operations": np.random.poisson(0.001),  # Very rare
                "relay_trip_count": 0,
                "load_percentage": load_pct,
                "ambient_temp": 30 + 5 * np.sin(2*np.pi*hour/24) + np.random.normal(0, 1),
                "label": "NORMAL"
            }
            data.append(record)
            
        return pd.DataFrame(data)
    
    def _get_load_profile(self, hour: int) -> float:
        """Realistic diurnal load curve for Indian grid"""
        # Peak: 10 AM - 2 PM, 7 PM - 10 PM
        profile = {
            0: 0.55, 1: 0.52, 2: 0.50, 3: 0.48, 4: 0.50, 5: 0.58,
            6: 0.68, 7: 0.75, 8: 0.82, 9: 0.88, 10: 0.92, 11: 0.95,
            12: 0.93, 13: 0.90, 14: 0.87, 15: 0.82, 16: 0.78, 17: 0.80,
            18: 0.85, 19: 0.92, 20: 0.95, 21: 0.90, 22: 0.78, 23: 0.65
        }
        return profile[hour] + np.random.normal(0, 0.03)
    
    def _calculate_oil_temperature(self, load_pct: float, ambient: float) -> float:
        """IEEE C57.91 thermal model for oil temperature"""
        # Top oil rise over ambient at rated load
        delta_theta_rated = 55  # °C (typical for ONAN cooling)
        
        # Current load factor
        K = load_pct / 100
        
        # Oil exponent (0.8 for ONAN, 0.9 for ONAF)
        n = 0.8
        
        top_oil_temp = ambient + delta_theta_rated * (K ** n)
        return top_oil_temp
    
    def inject_fault_scenario(self, base_data: pd.DataFrame, 
                              fault_type: str, 
                              start_idx: int,
                              fault_location: str = "feeder_3") -> pd.DataFrame:
        """
        Inject fault with physics-based disturbance propagation
        """
        data = base_data.copy()
        profile = FAULT_PROFILES[fault_type]
        
        # Fault duration (typically cleared in 3-5 cycles = 60-100ms)
        fault_samples = int(np.random.uniform(80, 150) / 1000 * 1)  # samples at 1Hz
        
        for i in range(start_idx, min(start_idx + fault_samples, len(data))):
            if fault_type == "L-G":
                # Single phase to ground
                data.loc[i, "V_400kV_R"] *= (1 - profile["voltage_drop"])
                data.loc[i, "I_400kV_R"] *= profile["current_rise"]
                data.loc[i, "relay_trip_count"] = 1
                
            elif fault_type == "3-phase":
                # Symmetrical fault - all phases affected equally
                drop = profile["voltage_drop"]
                rise = profile["current_rise"]
                data.loc[i, ["V_400kV_R", "V_400kV_Y", "V_400kV_B"]] *= (1 - drop)
                data.loc[i, ["I_400kV_R", "I_400kV_Y", "I_400kV_B"]] *= rise
                data.loc[i, "relay_trip_count"] = 1
                
            data.loc[i, "label"] = "FAULT"
            
        return data
    
    def inject_overload_scenario(self, base_data: pd.DataFrame,
                                  start_idx: int, duration_minutes: int = 30) -> pd.DataFrame:
        """Gradual overload leading to thermal stress"""
        data = base_data.copy()
        samples = duration_minutes * 60
        
        for i in range(start_idx, min(start_idx + samples, len(data))):
            # Ramp up load to 105-115%
            overload_factor = 1.0 + 0.15 * ((i - start_idx) / samples)
            
            data.loc[i, "load_percentage"] *= overload_factor
            data.loc[i, "I_400kV_R"] *= overload_factor
            data.loc[i, "active_power_MW"] *= overload_factor
            
            # Thermal consequence
            new_oil_temp = self._calculate_oil_temperature(
                data.loc[i, "load_percentage"], 
                data.loc[i, "ambient_temp"]
            )
            data.loc[i, "transformer_oil_temp"] = new_oil_temp
            data.loc[i, "winding_temp_R"] = new_oil_temp + 30
            
            # Warning state if oil temp > 95°C or winding > 110°C
            if new_oil_temp > 95 or data.loc[i, "winding_temp_R"] > 110:
                data.loc[i, "label"] = "WARNING"
                
        return data
    
    def inject_custom_values(self, base_data: pd.DataFrame,
                            timestamp_idx: int,
                            custom_params: Dict) -> pd.DataFrame:
        """Allow user to override specific parameters"""
        data = base_data.copy()
        
        for param, value in custom_params.items():
            if param in data.columns:
                data.loc[timestamp_idx, param] = value
                
        return data