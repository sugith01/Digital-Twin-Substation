5.1 Project Structure
```
substation-digital-twin/
│
├── app/
│   ├── main.py                      # FastAPI application entry
│   ├── config.py                    # Configuration management
│   │
│   ├── data_generator/
│   │   ├── synthetic_generator.py   # Physics-based data generation
│   │   ├── fault_injector.py        # Fault scenario injection
│   │   └── load_profiles.py         # Diurnal/seasonal patterns
│   │
│   ├── ml_models/
│   │   ├── anomaly_detector.py      # Isolation Forest + Autoencoder
│   │   ├── fault_predictor.py       # LSTM-Attention model
│   │   ├── predictive_maintenance.py # XGBoost + Weibull
│   │   └── model_registry.py        # MLflow integration
│   │
│   ├── digital_twin_engine/
│   │   ├── twin_state.py            # Asset state model
│   │   ├── synchronizer.py          # Real-time sync logic
│   │   └── simulator.py             # What-if analysis
│   │
│   ├── api/
│   │   ├── routes/
│   │   │   ├── data_endpoints.py    # /realtime-data, /inject-custom
│   │   │   ├── prediction_endpoints.py # /anomaly, /fault-prediction
│   │   │   ├── twin_endpoints.py    # /digital-twin, /simulate
│   │   │   └── admin_endpoints.py   # /train-model, /export-data
│   │   └── schemas.py               # Pydantic models
│   │
│   └── services/
│       ├── prediction_service.py    # Orchestrates ML inference
│       └── data_pipeline.py         # ETL for training data
│
├── models/                          # Saved ML models (.pkl, .h5)
├── data/                            # Generated datasets
├── logs/                            # Application logs
├── tests/                           # Unit & integration tests
├── requirements.txt
└── README.md