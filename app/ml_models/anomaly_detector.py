# ml_models/anomaly_detector.py

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras

class HybridAnomalyDetector:
    """
    Ensemble anomaly detection for EHV substations
    Combines statistical (IF) and deep learning (AE) approaches
    """
    
    def __init__(self, contamination=0.05):
        self.contamination = contamination  # Expected % of anomalies
        self.scaler = StandardScaler()
        
        # Isolation Forest for point anomalies
        self.iso_forest = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            max_samples=512,
            random_state=42
        )
        
        # Autoencoder for pattern anomalies
        self.autoencoder = self._build_autoencoder()
        
    def _build_autoencoder(self):
        """
        Autoencoder architecture for 18-dimensional sensor data
        Compression ratio: 18 → 6 → 18
        """
        input_dim = 18
        
        encoder = keras.Sequential([
            keras.layers.Dense(12, activation='relu', input_shape=(input_dim,)),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(6, activation='relu', name='bottleneck')
        ])
        
        decoder = keras.Sequential([
            keras.layers.Dense(12, activation='relu', input_shape=(6,)),
            keras.layers.Dropout(0.2),
            keras.layers.Dense(input_dim, activation='linear')
        ])
        
        autoencoder = keras.Sequential([encoder, decoder])
        autoencoder.compile(optimizer='adam', loss='mse')
        
        return autoencoder
    
    def fit(self, X_normal):
        """Train on NORMAL operating data only"""
        X_scaled = self.scaler.fit_transform(X_normal)
        
        # Train Isolation Forest
        self.iso_forest.fit(X_scaled)
        
        # Train Autoencoder
        self.autoencoder.fit(
            X_scaled, X_scaled,
            epochs=50,
            batch_size=32,
            validation_split=0.2,
            verbose=0
        )
        
        # Calculate reconstruction error threshold (95th percentile)
        reconstructions = self.autoencoder.predict(X_scaled)
        mse = np.mean(np.power(X_scaled - reconstructions, 2), axis=1)
        self.threshold = np.percentile(mse, 95)
        
    def predict(self, X):
        """
        Returns: dict with anomaly scores and classification
        """
        X_scaled = self.scaler.transform(X)
        
        # Isolation Forest score
        if_scores = self.iso_forest.decision_function(X_scaled)
        if_pred = self.iso_forest.predict(X_scaled)  # 1: normal, -1: anomaly
        
        # Autoencoder reconstruction error
        reconstructions = self.autoencoder.predict(X_scaled)
        ae_errors = np.mean(np.power(X_scaled - reconstructions, 2), axis=1)
        ae_pred = (ae_errors > self.threshold).astype(int)
        
        # Ensemble decision (both agree = high confidence)
        ensemble_pred = ((if_pred == -1) | (ae_pred == 1)).astype(int)
        
        # Normalize scores to [0, 1]
        anomaly_scores = (ae_errors / self.threshold).clip(0, 2) / 2
        
        return {
            "anomaly_score": anomaly_scores,
            "is_anomaly": ensemble_pred,
            "if_score": if_scores,
            "reconstruction_error": ae_errors,
            "confidence": np.abs(if_scores) * (ae_errors / self.threshold)
        }