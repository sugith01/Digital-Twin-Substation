# app/main.py

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, List, Optional
import pandas as pd
import numpy as np
from datetime import datetime

# Import internal modules
from data_generator.synthetic_generator import PhysicsBasedGenerator, SubstationConfig
from ml_models.anomaly_detector import HybridAnomalyDetector
from ml_models.fault_predictor import FaultPredictor
from ml_models.predictive_maintenance import PredictiveMaintenanceEngine
from digital_twin_engine.synchronizer import DigitalTwinSynchronizer

# Initialize FastAPI
app = FastAPI(
    title="Substation Digital Twin API",
    version="1.0.0",
    description="AI/ML backend for 400/220kV EHV substation monitoring"
)

# CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # React dev server
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
config = SubstationConfig()
data_gen = PhysicsBasedGenerator(config)
anomaly_model = HybridAnomalyDetector()
fault_model = FaultPredictor()
maintenance_model = PredictiveMaintenanceEngine()
twin_sync = DigitalTwinSynchronizer()

# Register assets in digital twin
twin_sync.register_asset("TR-01", "transformer")
twin_sync.register_asset("CB-400-1", "circuit_breaker")
twin_sync.register_asset("CB-400-2", "circuit_breaker")

# In-memory storage (use Redis/TimescaleDB in production)
current_data = None

#############################################
# PYDANTIC SCHEMAS
#############################################

class CustomValueInjection(BaseModel):
    timestamp_idx: int
    parameters: Dict[str, float]
    # Example: {"V_400kV_R": 350, "transformer_oil_temp": 105}

class FaultInjectionRequest(BaseModel):
    fault_type: str  # "L-G", "L-L", "L-L-G", "3-phase"
    start_idx: int
    fault_location: Optional[str] = "feeder_3"

class WhatIfScenario(BaseModel):
    asset_id: str
    scenario: Dict
    # Example: {"load_increase_pct": 20}

#############################################
# API ENDPOINTS
#############################################

@app.on_event("startup")
async def startup_event():
    """Initialize system on startup"""
    global current_data
    
    # Generate initial 24h dataset
    print("Generating initial dataset...")
    current_data = data_gen.generate_normal_operation(duration_hours=24)
    
    # Train models on normal data
    print("Training anomaly detection model...")
    feature_cols = [
        "V_400kV_R", "V_400kV_Y", "V_400kV_B",
        "I_400kV_R", "I_400kV_Y", "I_400kV_B",
        "frequency", "active_power_MW", "reactive_power_MVAR",
        "transformer_oil_temp", "winding_temp_R", "winding_temp_Y",
        "load_percentage", "SF6_pressure", "ambient_temp",
        "V_220kV_R", "power_factor", "busbar_temp"
    ]
    X_normal = current_data[current_data['label'] == 'NORMAL'][feature_cols].values
    anomaly_model.fit(X_normal)
    
    print("System ready!")

@app.get("/")
async def root():
    return {
        "service": "Substation Digital Twin API",
        "status": "operational",
        "version": "1.0.0"
    }

@app.get("/realtime-data")
async def get_realtime_data(latest_n: int = 100):
    """
    Returns latest N samples of sensor data
    Frontend polls this endpoint every 1-5 seconds
    """
    if current_data is None:
        raise HTTPException(status_code=503, detail="Data not initialized")
    
    latest = current_data.tail(latest_n)
    
    return {
        "timestamp": datetime.now().isoformat(),
        "sample_count": len(latest),
        "data": latest.to_dict(orient="records")
    }

@app.get("/anomaly-status")
async def get_anomaly_status():
    """
    Real-time anomaly detection results
    """
    if current_data is None:
        raise HTTPException(status_code=503, detail="Data not initialized")
    
    # Get latest 100 samples
    latest = current_data.tail(100)
    
    feature_cols = [
        "V_400kV_R", "V_400kV_Y", "V_400kV_B",
        "I_400kV_R", "I_400kV_Y", "I_400kV_B",
        "frequency", "active_power_MW", "reactive_power_MVAR",
        "transformer_oil_temp", "winding_temp_R", "winding_temp_Y",
        "load_percentage", "SF6_pressure", "ambient_temp",
        "V_220kV_R", "power_factor", "busbar_temp"
    ]
    
    X = latest[feature_cols].values
    predictions = anomaly_model.predict(X)
    
    # Get current anomaly state
    current_anomaly_score = float(predictions["anomaly_score"][-1])
    is_anomalous = bool(predictions["is_anomaly"][-1])
    
    return {
        "timestamp": datetime.now().isoformat(),
        "anomaly_score": current_anomaly_score,
        "is_anomaly": is_anomalous,
        "alert_level": "CRITICAL" if current_anomaly_score > 0.8 else 
                       "WARNING" if current_anomaly_score > 0.5 else "NORMAL",
        "reconstruction_error": float(predictions["reconstruction_error"][-1]),
        "confidence": float(predictions["confidence"][-1])
    }

@app.get("/fault-prediction")
async def get_fault_prediction():
    """
    Predicts probability of fault in next 1 hour
    """
    if current_data is None:
        raise HTTPException(status_code=503, detail="Data not initialized")
    
    # Prepare 24h sequence
    if len(current_data) < fault_model.lookback:
        return {
            "error": "Insufficient historical data",
            "required_hours": 24,
            "available_hours": len(current_data) / 3600
        }
    
    feature_cols = [
        "V_400kV_R", "V_400kV_Y", "V_400kV_B",
        "I_400kV_R", "I_400kV_Y", "I_400kV_B",
        "frequency", "active_power_MW", "reactive_power_MVAR",
        "transformer_oil_temp", "winding_temp_R", "winding_temp_Y",
        "load_percentage", "SF6_pressure", "ambient_temp",
        "V_220kV_R", "power_factor", "busbar_temp"
    ]
    
    # Get last 24 hours
    sequence = current_data.tail(fault_model.lookback)[feature_cols].values
    X = np.expand_dims(sequence, axis=0)
    
    prediction = fault_model.predict_fault_probability(X)
    
    return {
        "timestamp": datetime.now().isoformat(),
        "fault_probability": prediction["fault_probability"],
        "risk_level": prediction["risk_level"],
        "confidence": prediction["confidence"],
        "forecast_horizon_minutes": 60,
        "recommendation": (
            "Immediate action required" if prediction["risk_level"] == "HIGH" else
            "Monitor closely" if prediction["risk_level"] == "MEDIUM" else
            "Normal operation"
        )
    }

@app.get("/equipment-health")
async def get_equipment_health(asset_id: str = "TR-01"):
    """
    Predictive maintenance - RUL estimation
    """
    if current_data is None:
        raise HTTPException(status_code=503, detail="Data not initialized")
    
    # Use last 7 days for health assessment
    assessment_data = current_data.tail(7 * 24 * 3600)
    
    rul_prediction = maintenance_model.predict_RUL(assessment_data, asset_type='transformer')
    
    return {
        "timestamp": datetime.now().isoformat(),
        "asset_id": asset_id,
        "remaining_useful_life_days": rul_prediction["RUL_days"],
        "confidence_interval": {
            "lower": rul_prediction["RUL_lower_bound"],
            "upper": rul_prediction["RUL_upper_bound"],
            "level": rul_prediction["confidence_interval"]
        },
        "health_status": (
            "CRITICAL" if rul_prediction["RUL_days"] < 30 else
            "DEGRADED" if rul_prediction["RUL_days"] < 180 else
            "HEALTHY"
        ),
        "maintenance_recommendation": rul_prediction["recommendation"],
        "degradation_factors": rul_prediction["key_degradation_factors"]
    }

@app.post("/inject-custom-values")
async def inject_custom_values(injection: CustomValueInjection):
    """
    Allows user to manually inject parameter values for testing
    Example: Simulate sudden voltage drop
    """
    global current_data
    
    if current_data is None:
        raise HTTPException(status_code=503, detail="Data not initialized")
    
    current_data = data_gen.inject_custom_values(
        current_data,
        injection.timestamp_idx,
        injection.parameters
    )
    
    return {
        "status": "success",
        "message": f"Injected custom values at index {injection.timestamp_idx}",
        "parameters_modified": list(injection.parameters.keys())
    }

@app.post("/inject-fault")
async def inject_fault_scenario(fault_req: FaultInjectionRequest):
    """
    Inject a fault scenario into the dataset
    """
    global current_data
    
    if fault_req.fault_type not in ["L-G", "L-L", "L-L-G", "3-phase"]:
        raise HTTPException(status_code=400, detail="Invalid fault type")
    
    current_data = data_gen.inject_fault_scenario(
        current_data,
        fault_req.fault_type,
        fault_req.start_idx,
        fault_req.fault_location
    )
    
    return {
        "status": "success",
        "fault_type": fault_req.fault_type,
        "injected_at_index": fault_req.start_idx,
        "location": fault_req.fault_location
    }

@app.get("/digital-twin")
async def get_digital_twin_state():
    """
    Returns complete digital twin state of substation
    """
    if current_data is None:
        raise HTTPException(status_code=503, detail="Data not initialized")
    
    # Update twins from latest sensor data
    latest_sensor = current_data.tail(1).to_dict(orient="records")[0]
    twin_sync.sync_from_sensors(latest_sensor)
    
    # Update from AI predictions
    # (In production, this would be triggered by background jobs)
    
    overview = twin_sync.get_substation_overview()
    
    return {
        "timestamp": datetime.now().isoformat(),
        "twin_state": overview
    }

@app.post("/simulate-what-if")
async def simulate_scenario(scenario: WhatIfScenario):
    """
    Run what-if simulation on digital twin
    Example: "What if load increases by 25%?"
    """
    if scenario.asset_id not in twin_sync.twins:
        raise HTTPException(status_code=404, detail="Asset not found")
    
    twin = twin_sync.twins[scenario.asset_id]
    simulated_result = twin.simulate_what_if(scenario.scenario)
    
    return {
        "timestamp": datetime.now().isoformat(),
        "asset_id": scenario.asset_id,
        "scenario": scenario.scenario,
        "simulated_state": simulated_result
    }

@app.post("/regenerate-dataset")
async def regenerate_dataset(background_tasks: BackgroundTasks, duration_hours: int = 24):
    """
    Generate fresh dataset (useful for experiments)
    """
    def generate():
        global current_data
        current_data = data_gen.generate_normal_operation(duration_hours=duration_hours)
    
    background_tasks.add_task(generate)
    
    return {
        "status": "started",
        "message": f"Generating {duration_hours}h of data in background"
    }

@app.get("/system-metrics")
async def get_system_metrics():
    """
    Overall system health metrics for dashboard
    """
    if current_data is None:
        return {"status": "initializing"}
    
    latest = current_data.tail(100)
    
    return {
        "timestamp": datetime.now().isoformat(),
        "data_samples_available": len(current_data),
        "current_operating_state": latest['label'].value_counts().to_dict(),
        "avg_voltage_400kV": float(latest['V_400kV_R'].mean()),
        "avg_load_percentage": float(latest['load_percentage'].mean()),
        "max_temperature": float(latest['transformer_oil_temp'].max()),
        "frequency_deviation": float(abs(latest['frequency'].mean() - 50.0)),
        "total_faults_detected": int((current_data['label'] == 'FAULT').sum()),
        "models_loaded": {
            "anomaly_detector": True,
            "fault_predictor": True,
            "maintenance_engine": True
        }
    }