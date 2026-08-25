"""
Configuration module for the Multi-User AI Face-Verified ATM Banking System.
Defines paths, security thresholds, user settings, and UI theme constants.
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REGISTERED_FACES_DIR = DATA_DIR / "registered_faces"
FACE_SAMPLES_DIR = DATA_DIR / "face_samples"
TRANSACTION_CSV_PATH = DATA_DIR / "transaction_data.csv"
MODELS_DIR = BASE_DIR / "models"
FRAUD_MODEL_PATH = MODELS_DIR / "fraud_detection_model.pkl"
EXPORTS_DIR = BASE_DIR / "exports"
ASSETS_DIR = BASE_DIR / "assets"
ICONS_DIR = ASSETS_DIR / "icons"
DATABASE_PATH = BASE_DIR / "atm_database.db"

# Ensure all directories exist
for directory in [DATA_DIR, REGISTERED_FACES_DIR, FACE_SAMPLES_DIR, MODELS_DIR, EXPORTS_DIR, ASSETS_DIR, ICONS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# Application Branding
APP_TITLE = "AI Face-Verified ATM System"
APP_SUBTITLE = "Multi-User Secure Banking Through Intelligent Biometric Verification"
APP_VERSION = "3.0 Multi-User Pro"
BANK_NAME = "NEXUS SECURE DIGITAL BANK"
CURRENCY_SYMBOL = "₹"

# Camera and Face Verification Settings
CAMERA_INDEX = 0
FACE_MATCH_THRESHOLD = 0.72  # Cosine similarity threshold for verification (0.0 to 1.0)
FACE_SAMPLES_REQUIRED = 5    # Required samples captured per user
FACE_MIN_SIZE = (90, 90)     # Minimum face bounding box size (pixels)
MAX_FACE_VERIFICATION_ATTEMPTS = 3
FACE_VERIFICATION_REQUIRED_FOR_WITHDRAWAL = True
HAAR_CASCADE_PATH = ASSETS_DIR / "haarcascade_frontalface_default.xml"

# User Defaults
DEFAULT_INITIAL_BALANCE = 0.0
DEMO_ACCOUNT_NUMBER = "1234567890"
DEMO_PIN = "1234"
DEMO_USER_NAME = "Demo User"
DEMO_INITIAL_BALANCE = 50000.0

# Fraud Detection Settings
FRAUD_RISK_THRESHOLD = 0.65  # Above this score, transaction is flagged as suspicious

# Modern Dark Banking UI Theme Palette
THEME = {
    "bg_dark": "#0B132B",          # Deepest background
    "bg_card": "#1C2541",          # Card / container background
    "bg_surface": "#253257",       # Surface / elevated elements
    "bg_input": "#131C38",         # Text input background
    "accent_cyan": "#00ADB5",      # High-tech cyan accent
    "accent_blue": "#3A86FF",      # Primary action blue
    "accent_purple": "#7209B7",    # Secondary accent
    "text_primary": "#FFFFFF",     # Main headers and high-contrast text
    "text_secondary": "#A0ABC0",   # Subtitles and labels
    "text_muted": "#64748B",       # Muted placeholders
    "success": "#00D26A",          # Verification passed / successful action
    "warning": "#FF9F1C",          # Suspicious transaction / alert
    "danger": "#F05454",           # Verification failed / locked / error
    "border": "#2A3A63",           # Subtle border line
    "btn_primary": "#00ADB5",      # Main button color
    "btn_primary_hover": "#00C9D2",
    "btn_danger": "#F05454",
    "btn_danger_hover": "#FF6B6B",
    "btn_success": "#00D26A",
    "btn_success_hover": "#10E07A",
}

# Typography
FONT_FAMILY = "Segoe UI"
FONTS = {
    "title": (FONT_FAMILY, 20, "bold"),
    "subtitle": (FONT_FAMILY, 12),
    "header": (FONT_FAMILY, 16, "bold"),
    "card_title": (FONT_FAMILY, 13, "bold"),
    "body": (FONT_FAMILY, 11),
    "body_bold": (FONT_FAMILY, 11, "bold"),
    "small": (FONT_FAMILY, 9),
    "balance": (FONT_FAMILY, 24, "bold"),
    "keypad": (FONT_FAMILY, 14, "bold"),
    "status": (FONT_FAMILY, 11, "bold"),
}
