"""
Authentication and Session Management module for the Multi-User AI Face-Verified ATM.
Handles PIN verification, multi-user session state tracking, and security locks.
"""

from typing import Optional, Dict, Any, Tuple
from datetime import datetime
import config
from src.database import get_user, hash_pin

class Session:
    """Singleton session tracker for active user state and security flags."""
    _current_user: Optional[Dict[str, Any]] = None
    _is_face_verified: bool = False
    _login_timestamp: Optional[datetime] = None
    _verification_timestamp: Optional[datetime] = None
    _attempts_count: int = 0
    _session_data: Dict[str, Any] = {}

    @classmethod
    def login(cls, user_data: Dict[str, Any]) -> None:
        """Establish a new user session. Note: Face verification starts as False."""
        cls._current_user = user_data
        cls._is_face_verified = False
        cls._login_timestamp = datetime.now()
        cls._verification_timestamp = None
        cls._attempts_count = 0
        cls._session_data = {}

    @classmethod
    def set_face_verified(cls, status: bool = True) -> None:
        """Mark face verification status for the active user session."""
        cls._is_face_verified = status
        if status:
            cls._verification_timestamp = datetime.now()

    @classmethod
    def is_face_verified(cls) -> bool:
        """Return true only if the active session has successfully verified face."""
        return cls._is_face_verified and cls._current_user is not None

    @classmethod
    def get_user(cls) -> Optional[Dict[str, Any]]:
        """Get currently authenticated user record."""
        return cls._current_user

    @classmethod
    def refresh_user_data(cls) -> None:
        """Refresh current user record from database to update balance etc."""
        if cls._current_user:
            updated = get_user(cls._current_user["account_number"])
            if updated:
                cls._current_user = updated

    @classmethod
    def logout(cls) -> None:
        """Wipe session state, locking all withdrawal and verification rights."""
        cls._current_user = None
        cls._is_face_verified = False
        cls._login_timestamp = None
        cls._verification_timestamp = None
        cls._attempts_count = 0
        cls._session_data = {}

    @classmethod
    def is_logged_in(cls) -> bool:
        """Check if an active session exists."""
        return cls._current_user is not None


def authenticate_credentials(account_number: str, pin: str) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """
    Validate user credentials against SQLite database.
    Returns: (is_success, message, user_dict)
    """
    account_number = str(account_number).strip()
    pin = str(pin).strip()

    if not account_number:
        return False, "Please enter your Account Number.", None

    if not pin:
        return False, "Please enter your 4-digit ATM PIN.", None

    if len(pin) != 4 or not pin.isdigit():
        return False, "ATM PIN must be exactly 4 numeric digits.", None

    user = get_user(account_number)
    if not user:
        return False, f"Account '{account_number}' not found. Please check or register a new account.", None

    pin_hashed = hash_pin(pin)
    if user["pin_hash"] != pin_hashed:
        return False, "Incorrect ATM PIN. Access Denied.", None

    # Login successful, establish session
    Session.login(user)
    return True, f"Login successful. Welcome, {user.get('full_name', user.get('name', 'User'))}!", user


def mask_account_number(acc_num: str) -> str:
    """Format account number with partial masking (e.g., 'XXXX-XXXX-890')."""
    acc_num = str(acc_num).strip()
    if len(acc_num) <= 4:
        return acc_num
    visible_end = acc_num[-4:]
    masked_front = "X" * (len(acc_num) - 4)
    if len(acc_num) >= 8:
        mid = len(masked_front) // 2
        return f"{masked_front[:mid]}-{masked_front[mid:]}-{visible_end}"
    return f"{masked_front}{visible_end}"
