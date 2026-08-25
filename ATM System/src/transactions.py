"""
Transactions business logic module for the Multi-User AI Face-Verified ATM Banking System.
Enforces the mandatory Face Verification gate on withdrawals, validates balances,
integrates ML transaction risk assessment, and logs all events to SQLite per user.
"""

from datetime import datetime
from typing import Tuple, Optional, Dict, Any, List
import config
from src.authentication import Session
from src.database import (
    get_user, 
    update_user_balance, 
    record_transaction, 
    get_transactions
)
from src.fraud_detection import predict_transaction_risk

def process_deposit(account_number: str, amount: float, description: str = "ATM Cash Deposit") -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """
    Process a cash deposit into the logged-in user's account.
    """
    account_number = str(account_number).strip()
    if amount <= 0:
        return False, "Deposit amount must be greater than zero.", None

    if amount > 1000000:
        return False, "Deposit amount exceeds single ATM transaction limit (₹10,00,000).", None

    user = get_user(account_number)
    if not user:
        return False, "Account not found.", None

    current_balance = user["balance"]
    new_balance = current_balance + amount

    now = datetime.now()
    risk_score, risk_status, _ = predict_transaction_risk(
        amount=amount,
        current_hour=now.hour,
        balance_before=current_balance
    )

    if not update_user_balance(account_number, new_balance):
        return False, "Database update error during deposit.", None

    tx_id = record_transaction(
        account_number=account_number,
        transaction_type="DEPOSIT",
        amount=amount,
        balance_after=new_balance,
        risk_score=risk_score,
        risk_status=risk_status,
        description=description
    )

    Session.refresh_user_data()

    tx_details = {
        "transaction_id": tx_id,
        "account_number": account_number,
        "type": "DEPOSIT",
        "amount": amount,
        "previous_balance": current_balance,
        "new_balance": new_balance,
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "risk_score": risk_score,
        "risk_status": risk_status
    }

    return True, f"Successfully deposited {config.CURRENCY_SYMBOL}{amount:,.2f}.", tx_details


def process_withdrawal(
    account_number: str, 
    amount: float, 
    force_override_fraud_warning: bool = False,
    description: str = "ATM Cash Withdrawal"
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """
    Process a cash withdrawal from the logged-in user's account.
    
    CORE MULTI-USER SECURITY RULE:
    Money must NOT be withdrawn until the logged-in user's registered face is successfully verified!
    """
    account_number = str(account_number).strip()
    
    # 1. ENFORCE MANDATORY BIOMETRIC SECURITY GATE
    if config.FACE_VERIFICATION_REQUIRED_FOR_WITHDRAWAL and not Session.is_face_verified():
        return False, "SECURITY BLOCK: Face verification required!\nYou cannot withdraw money until your registered face is detected and verified.", None

    if amount <= 0:
        return False, "Withdrawal amount must be greater than zero.", None

    user = get_user(account_number)
    if not user:
        return False, "Account not found.", None

    current_balance = user["balance"]

    if amount > current_balance:
        return False, f"Insufficient balance! Your available balance is {config.CURRENCY_SYMBOL}{current_balance:,.2f}.", None

    # Calculate past metrics for ML risk scoring
    past_txs = get_transactions(account_number, limit=10)
    prev_amounts = [t["amount"] for t in past_txs] if past_txs else [amount]
    avg_past = sum(prev_amounts) / len(prev_amounts) if prev_amounts else amount

    now = datetime.now()
    risk_score, risk_status, risk_explanation = predict_transaction_risk(
        amount=amount,
        current_hour=now.hour,
        balance_before=current_balance,
        prev_tx_count_24h=len(past_txs),
        avg_past_amount=avg_past
    )

    if risk_status == "SUSPICIOUS" and not force_override_fraud_warning:
        return False, f"RISK_WARNING: AI Risk Predictor flagged this transaction ({risk_explanation}). Confirmation required.", {
            "is_risk_warning": True,
            "risk_score": risk_score,
            "risk_status": risk_status,
            "risk_explanation": risk_explanation,
            "amount": amount
        }

    new_balance = current_balance - amount

    if not update_user_balance(account_number, new_balance):
        return False, "Database update error during withdrawal.", None

    tx_id = record_transaction(
        account_number=account_number,
        transaction_type="WITHDRAWAL",
        amount=amount,
        balance_after=new_balance,
        risk_score=risk_score,
        risk_status=risk_status,
        description=description
    )

    Session.refresh_user_data()

    tx_details = {
        "transaction_id": tx_id,
        "account_number": account_number,
        "type": "WITHDRAWAL",
        "amount": amount,
        "previous_balance": current_balance,
        "new_balance": new_balance,
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "risk_score": risk_score,
        "risk_status": risk_status
    }

    return True, f"Withdrawal of {config.CURRENCY_SYMBOL}{amount:,.2f} successful. Please collect your cash.", tx_details


def get_account_mini_statement(account_number: str, count: int = 5) -> List[Dict[str, Any]]:
    """Retrieve mini statement containing the latest N transactions for the active account."""
    return get_transactions(str(account_number).strip(), limit=count)


def get_account_summary(account_number: str) -> Optional[Dict[str, Any]]:
    """Get complete account summary for balance inquiry."""
    user = get_user(str(account_number).strip())
    if not user:
        return None
    
    last_tx = get_transactions(user["account_number"], limit=1)
    
    return {
        "account_number": user["account_number"],
        "name": user.get("full_name", user.get("name", "User")),
        "balance": user["balance"],
        "face_registered": bool(user["face_registered"]),
        "last_transaction": last_tx[0] if last_tx else None,
        "as_of_time": datetime.now().strftime("%d-%b-%Y %I:%M:%S %p")
    }
