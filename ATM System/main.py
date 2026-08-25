"""
Main entry point for the Multi-User AI Face-Verified ATM Banking System.
Initializes directories, SQLite database, machine learning risk models, and starts the GUI.
"""

import sys
import os
import config
from src.database import init_db
from src.fraud_detection import get_fraud_model
from src.gui import ModernATMApp

def bootstrap_application():
    """Perform pre-launch system validation and multi-user asset initialization."""
    print("=" * 65)
    print(f" {config.APP_TITLE}")
    print(f" {config.APP_SUBTITLE}")
    print("=" * 65)

    # 1. Ensure required multi-user directories exist
    print("[1/4] Checking and creating application directories...")
    for directory in [
        config.DATA_DIR, 
        config.REGISTERED_FACES_DIR, 
        config.FACE_SAMPLES_DIR, 
        config.MODELS_DIR, 
        config.EXPORTS_DIR, 
        config.ASSETS_DIR
    ]:
        directory.mkdir(parents=True, exist_ok=True)
    print("      ✓ Multi-user storage directories verified.")

    # 2. Initialize database
    print("[2/4] Initializing SQLite database and checking accounts...")
    init_db()
    print(f"      ✓ Database online at: {config.DATABASE_PATH}")
    print(f"      ✓ Demo Account seeded: {config.DEMO_ACCOUNT_NUMBER} | PIN: {config.DEMO_PIN}")

    # 3. Check ML model & synthetic transaction dataset
    print("[3/4] Checking AI Fraud Detection & Transaction Risk ML pipeline...")
    model_payload = get_fraud_model()
    print(f"      ✓ Active Classifier: {model_payload.get('model_name', 'RandomForest')}")
    print(f"      ✓ Model Accuracy: {model_payload.get('accuracy', 0.0)*100:.2f}% | F1-Score: {model_payload.get('f1_score', 0.0):.4f}")

    # 4. Launch GUI Application
    print("[4/4] Launching Multi-User ATM Graphical User Interface...")
    print("=" * 65)
    print("System operational. ATM Terminal is ready for multi-user banking.")
    print("=" * 65)

    app = ModernATMApp()
    app.mainloop()

if __name__ == "__main__":
    bootstrap_application()
