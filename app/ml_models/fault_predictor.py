# ml_models/fault_predictor.py

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

class FaultPredictor:
    """
    LSTM-based fault forecasting with attention mechanism
    Predicts P(fault | next 1 hour) based on 24h historical window
    """
    
    def __init__(self, lookback_hours=24, forecast_horizon_minutes=60):
        self.lookback = lookback_hours * 3600  # samples at 1Hz
        self.horizon = forecast_horizon_minutes * 60
        self.model = self._build_model()
        
    def _build_model(self):
        """
        Architecture:
        Input (24h × 18 features) → LSTM(128) → Attention → LSTM(64) → Dense → P(fault)
        """
        inputs = keras.Input(shape=(self.lookback, 18))
        
        # First LSTM layer
        lstm1 = layers.LSTM(128, return_sequences=True)(inputs)
        lstm1 = layers.Dropout(0.3)(lstm1)
        
        # Attention mechanism
        attention = layers.Attention()([lstm1, lstm1])
        
        # Second LSTM layer
        lstm2 = layers.LSTM(64)(attention)
        lstm2 = layers.Dropout(0.3)(lstm2)
        
        # Dense layers
        dense = layers.Dense(32, activation='relu')(lstm2)
        output = layers.Dense(1, activation='sigmoid', name='fault_probability')(dense)
        
        model = keras.Model(inputs=inputs, outputs=output)
        model.compile(
            optimizer=keras.optimizers.Adam(1e-4),
            loss='binary_crossentropy',
            metrics=['accuracy', 'AUC', 'Precision', 'Recall']
        )
        
        return model
    
    def prepare_sequences(self, df, target_column='label'):
        """Create sliding windows"""
        X, y = [], []
        
        feature_cols = [
            "V_400kV_R", "V_400kV_Y", "V_400kV_B",
            "I_400kV_R", "I_400kV_Y", "I_400kV_B",
            "frequency", "active_power_MW", "reactive_power_MVAR",
            "transformer_oil_temp", "winding_temp_R", "winding_temp_Y",
            "load_percentage", "SF6_pressure", "ambient_temp",
            "V_220kV_R", "power_factor", "busbar_temp"
        ]
        
        for i in range(len(df) - self.lookback - self.horizon):
            X.append(df.iloc[i:i+self.lookback][feature_cols].values)
            
            # Label as 1 if ANY fault occurs in next hour
            future_labels = df.iloc[i+self.lookback:i+self.lookback+self.horizon][target_column]
            y.append(1 if (future_labels == "FAULT").any() else 0)
            
        return np.array(X), np.array(y)
    
    def train(self, X_train, y_train, X_val, y_val):
        """Train with early stopping and class balancing"""
        
        # Handle class imbalance (faults are rare)
        class_weight = {
            0: 1.0,
            1: len(y_train) / (2 * np.sum(y_train))  # Inverse frequency
        }
        
        callbacks = [
            keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True),
            keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=5)
        ]
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=100,
            batch_size=32,
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def predict_fault_probability(self, X_realtime):
        """Returns fault probability for next hour"""
        proba = self.model.predict(X_realtime)
        
        # Categorize risk level
        risk_levels = np.select(
            [proba < 0.3, proba < 0.7, proba >= 0.7],
            ["LOW", "MEDIUM", "HIGH"]
        )
        
        return {
            "fault_probability": float(proba[0][0]),
            "risk_level": risk_levels[0],
            "confidence": float(np.max([proba[0][0], 1 - proba[0][0]]))
        }