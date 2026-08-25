"""
User Registration module for the Multi-User AI Face-Verified ATM Banking System.
Validates input fields, checks account uniqueness, and registers new users in SQLite.
"""

import re
from typing import Tuple, Optional, Dict, Any
from pathlib import Path
import config
from src.database import create_user_account, get_user

def validate_full_name(name: str) -> Tuple[bool, str]:
    """Validate full name."""
    name = str(name).strip()
    if not name:
        return False, "Full Name cannot be empty."
    if len(name) < 2:
        return False, "Full Name must be at least 2 characters long."
    if not re.match(r"^[a-zA-Z\s\.\']+$", name):
        return False, "Full Name can only contain alphabetical letters, spaces, and periods."
    return True, ""

def validate_account_number(acc_num: str) -> Tuple[bool, str]:
    """Validate account number uniqueness and numeric format."""
    acc_num = str(acc_num).strip()
    if not acc_num:
        return False, "Account Number cannot be empty."
    if not acc_num.isdigit():
        return False, "Account Number must contain only numeric digits."
    if len(acc_num) < 6 or len(acc_num) > 16:
        return False, "Account Number must be between 6 and 16 digits long."
    if get_user(acc_num) is not None:
        return False, f"Account Number '{acc_num}' is already registered. Please choose a different number or log in."
    return True, ""

def validate_pin(pin: str, confirm_pin: str) -> Tuple[bool, str]:
    """Validate ATM PIN format and confirmation match."""
    pin = str(pin).strip()
    confirm_pin = str(confirm_pin).strip()
    
    if not pin:
        return False, "ATM PIN cannot be empty."
    if len(pin) != 4 or not pin.isdigit():
        return False, "ATM PIN must be exactly 4 numeric digits."
    if not confirm_pin:
        return False, "Please confirm your 4-digit ATM PIN."
    if pin != confirm_pin:
        return False, "ATM PIN and Confirm PIN do not match."
    return True, ""

def validate_initial_balance(amount_str: str) -> Tuple[bool, str, float]:
    """Validate initial deposit balance."""
    amount_str = str(amount_str).strip()
    if not amount_str:
        return True, "", config.DEFAULT_INITIAL_BALANCE
    try:
        val = float(amount_str)
        if val < 0:
            return False, "Initial Balance cannot be negative.", 0.0
        if val > 10000000:
            return False, "Initial Balance exceeds permissible maximum limit (₹1,00,00,000).", 0.0
        return True, "", val
    except ValueError:
        return False, "Initial Balance must be a valid numeric amount.", 0.0

def validate_email(email: str) -> Tuple[bool, str]:
    """Validate email address if provided."""
    email = str(email).strip()
    if not email:
        return True, ""
    pattern = r"^[\w\.-]+@[\w\.-]+\.\w+$"
    if not re.match(pattern, email):
        return False, "Invalid email address format."
    return True, ""

def validate_phone(phone: str) -> Tuple[bool, str]:
    """Validate phone number if provided."""
    phone = str(phone).strip()
    if not phone:
        return True, ""
    cleaned = re.sub(r"[\s\-\(\)\+]", "", phone)
    if not cleaned.isdigit() or len(cleaned) < 7 or len(cleaned) > 15:
        return False, "Invalid phone number format."
    return True, ""

def register_user(
    full_name: str,
    account_number: str,
    pin: str,
    confirm_pin: str,
    initial_balance_str: str = "0",
    email: str = "",
    phone: str = ""
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """
    Validate all inputs and create a new multi-user bank account.
    """
    # 1. Full Name Validation
    valid_name, err = validate_full_name(full_name)
    if not valid_name:
        return False, err, None

    # 2. Account Number Validation
    valid_acc, err = validate_account_number(account_number)
    if not valid_acc:
        return False, err, None

    # 3. PIN Validation
    valid_pin, err = validate_pin(pin, confirm_pin)
    if not valid_pin:
        return False, err, None

    # 4. Initial Balance Validation
    valid_bal, err, init_bal = validate_initial_balance(initial_balance_str)
    if not valid_bal:
        return False, err, None

    # 5. Optional Email Validation
    valid_em, err = validate_email(email)
    if not valid_em:
        return False, err, None

    # 6. Optional Phone Validation
    valid_ph, err = validate_phone(phone)
    if not valid_ph:
        return False, err, None

    # 7. Create Account in Database
    success, msg, user = create_user_account(
        full_name=full_name.strip(),
        account_number=account_number.strip(),
        pin=pin.strip(),
        initial_balance=init_bal,
        email=email.strip(),
        phone=phone.strip()
    )

    if not success:
        return False, msg, None

    # 8. Create user-specific face folder
    user_face_dir = config.REGISTERED_FACES_DIR / account_number.strip()
    user_face_dir.mkdir(parents=True, exist_ok=True)

    return True, "Account registered successfully! Please proceed to Biometric Face Enrollment.", user
