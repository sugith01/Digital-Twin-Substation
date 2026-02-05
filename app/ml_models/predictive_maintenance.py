# ml_models/predictive_maintenance.py

import xgboost as xgb
import numpy as np
from scipy.stats import weibull_min

class PredictiveMaintenanceEngine:
    """
    Estimates Remaining Useful Life (RUL) for transformer and circuit breaker
    Based on thermal stress accumulation and mechanical wear
    """
    
    def __init__(self):
        self.transformer_model = xgb.XGBRegressor(
            objective='reg:squarederror',
            n_estimators=200,
            max_depth=6,
            learning_rate=0.05
        )
        
        self.cb_model = xgb.XGBRegressor(
            objective='reg:squarederror',
            n_estimators=150,
            max_depth=5
        )
        
    def engineer_features(self, df):
        """
        Create degradation indicators based on IEEE standards
        """
        features = {}
        
        # Transformer health indicators
        features['total_thermal_cycles'] = self._count_thermal_cycles(
            df['transformer_oil_temp']
        )
        features['aging_acceleration'] = self._calculate_aging_factor(
            df['winding_temp_R']
        )
        features['overload_hours'] = (df['load_percentage'] > 100).sum() / 3600
        features['max_oil_temp_ever'] = df['transformer_oil_temp'].max()
        features['avg_load_factor'] = df['load_percentage'].mean() / 100
        
        # Circuit breaker health indicators
        features['total_operations'] = df['CB_operations'].sum()
        features['high_current_breaks'] = (df['I_400kV_R'] > 1.5 * 2000).sum()
        features['SF6_degradation'] = (6.5 - df['SF6_pressure'].mean()) / 6.5
        
        return features
    
    def _count_thermal_cycles(self, temp_series):
        """Count significant temperature swings (>10°C)"""
        cycles = 0
        peaks = []
        
        for i in range(1, len(temp_series)-1):
            if temp_series.iloc[i] > temp_series.iloc[i-1] and \
               temp_series.iloc[i] > temp_series.iloc[i+1]:
                peaks.append(temp_series.iloc[i])
                
        valleys = []
        for i in range(1, len(temp_series)-1):
            if temp_series.iloc[i] < temp_series.iloc[i-1] and \
               temp_series.iloc[i] < temp_series.iloc[i+1]:
                valleys.append(temp_series.iloc[i])
                
        # Count cycles with ΔT > 10°C
        for p in peaks:
            for v in valleys:
                if abs(p - v) > 10:
                    cycles += 0.5  # Half cycle
                    
        return cycles
    
    def _calculate_aging_factor(self, winding_temp):
        """
        IEEE C57.91 Aging Acceleration Factor
        FAA = exp[(15000/383) - (15000/(273 + θ_H))]
        where θ_H = hotspot temperature
        """
        theta_rated = 110  # °C (rated hotspot for Class A insulation)
        
        FAA = np.exp(
            (15000 / (273 + theta_rated)) - 
            (15000 / (273 + winding_temp.mean()))
        )
        
        return FAA
    
    def train_transformer_model(self, historical_data, actual_failures):
        """
        Train on historical failure data
        X: engineered features, y: RUL in days
        """
        X_train = []
        y_train = []
        
        for asset_id, failure_date in actual_failures.items():
            asset_data = historical_data[historical_data['asset_id'] == asset_id]
            
            # Create training samples at different time points
            for months_before in range(1, 25):  # 2 years of data
                snapshot_date = failure_date - pd.DateOffset(months=months_before)
                snapshot_data = asset_data[asset_data['timestamp'] <= snapshot_date]
                
                if len(snapshot_data) > 100:
                    features = self.engineer_features(snapshot_data)
                    X_train.append(list(features.values()))
                    y_train.append(months_before * 30)  # Convert to days
                    
        self.transformer_model.fit(np.array(X_train), np.array(y_train))
        
    def predict_RUL(self, current_data, asset_type='transformer'):
        """
        Returns RUL estimate with confidence bounds
        """
        features = self.engineer_features(current_data)
        X = np.array([list(features.values())])
        
        if asset_type == 'transformer':
            rul_days = self.transformer_model.predict(X)[0]
        else:
            rul_days = self.cb_model.predict(X)[0]
            
        # Weibull confidence bounds (shape parameter β=2 typical for wear-out)
        beta = 2.0
        eta = rul_days * 1.2  # Scale parameter
        
        lower_bound = weibull_min.ppf(0.1, beta, scale=eta)
        upper_bound = weibull_min.ppf(0.9, beta, scale=eta)
        
        # Maintenance recommendation
        if rul_days < 30:
            recommendation = "URGENT: Schedule immediate inspection"
        elif rul_days < 90:
            recommendation = "Plan maintenance within 1 quarter"
        elif rul_days < 365:
            recommendation = "Monitor closely, plan annual shutdown"
        else:
            recommendation = "Normal operation, routine monitoring"
            
        return {
            "RUL_days": float(rul_days),
            "RUL_lower_bound": float(lower_bound),
            "RUL_upper_bound": float(upper_bound),
            "confidence_interval": "80%",
            "recommendation": recommendation,
            "key_degradation_factors": self._identify_top_factors(features)
        }
    
    def _identify_top_factors(self, features):
        """Use SHAP values to explain prediction"""
        # Simplified - in production, use shap.TreeExplainer
        return {
            "thermal_cycles": features.get('total_thermal_cycles', 0),
            "aging_factor": features.get('aging_acceleration', 1.0),
            "overload_exposure": features.get('overload_hours', 0)
        }