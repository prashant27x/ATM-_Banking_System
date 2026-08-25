"""
Reports and Receipts module for the Multi-User AI Face-Verified ATM Banking System.
Generates printable digital ATM slips and exports user-isolated transaction statements to CSV.
"""

import os
import csv
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from pathlib import Path
import config
from src.authentication import mask_account_number
from src.database import get_transactions, get_user

def generate_receipt_text(tx_data: Dict[str, Any]) -> str:
    """
    Format a transaction summary into a clean, professional ATM receipt slip.
    """
    acc_num = tx_data.get("account_number", "")
    masked_acc = mask_account_number(acc_num)
    tx_id = tx_data.get("transaction_id", "N/A")
    tx_type = tx_data.get("type", tx_data.get("transaction_type", "TRANSACTION"))
    amount = float(tx_data.get("amount", 0.0))
    balance_after = float(tx_data.get("new_balance", tx_data.get("balance_after", 0.0)))
    tx_date = tx_data.get("date", datetime.now().strftime("%Y-%m-%d"))
    tx_time = tx_data.get("time", datetime.now().strftime("%H:%M:%S"))
    risk_status = tx_data.get("risk_status", "NORMAL")

    slip = f"""
==================================================
           {config.BANK_NAME}
        SECURE DIGITAL ATM TERMINAL
==================================================
Date: {tx_date}                  Time: {tx_time}
Terminal ID: ATM-SEC-0921            Location: HUB-101
--------------------------------------------------
TRANSACTION RECORD : {tx_type}
TRANSACTION ID     : {tx_id}
ACCOUNT NUMBER     : {masked_acc}
AUTH METHOD        : USER BIOMETRIC VERIFIED [OK]
AI RISK EVALUATION : {risk_status}
--------------------------------------------------
TRANSACTION AMOUNT : {config.CURRENCY_SYMBOL}{amount:12,.2f}
AVAILABLE BALANCE  : {config.CURRENCY_SYMBOL}{balance_after:12,.2f}
--------------------------------------------------
   STATUS: COMPLETED / CASH DISPENSED SUCCESS
==================================================
 Thank you for banking with Nexus Secure ATM!
    Please retain this receipt for your records.
  24x7 Customer Helpline: 1800-NEXUS-BANK (Toll-Free)
==================================================
"""
    return slip.strip()


def export_transactions_to_csv(account_number: str) -> Tuple[bool, str]:
    """
    Export all transactions strictly for the given account to a formatted CSV file in exports/.
    """
    try:
        user = get_user(str(account_number).strip())
        name = user.get("full_name", user.get("name", "Account Holder")) if user else "Account"
        txs = get_transactions(str(account_number).strip())
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"statement_{account_number}_{timestamp}.csv"
        file_path = config.EXPORTS_DIR / filename
        
        with open(file_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            # Header info
            writer.writerow([config.BANK_NAME, "ACCOUNT STATEMENT"])
            writer.writerow(["Generated On", datetime.now().strftime("%Y-%m-%d %H:%M:%S")])
            writer.writerow(["Account Holder", name])
            writer.writerow(["Account Number", mask_account_number(account_number)])
            writer.writerow(["Current Balance", f"{config.CURRENCY_SYMBOL}{user['balance']:,.2f}" if user else "0.00"])
            writer.writerow([]) # blank line
            
            # Table headers
            writer.writerow([
                "Transaction ID", 
                "Date", 
                "Time", 
                "Type", 
                "Amount (INR)", 
                "Balance After (INR)", 
                "Risk Score", 
                "Risk Status", 
                "Description"
            ])
            
            for t in txs:
                writer.writerow([
                    t["transaction_id"],
                    t["date"],
                    t["time"],
                    t["transaction_type"],
                    f"{t['amount']:.2f}",
                    f"{t['balance_after']:.2f}",
                    f"{t['risk_score']:.2f}",
                    t["risk_status"],
                    t.get("description", "")
                ])
                
        return True, str(file_path)
    except Exception as e:
        return False, str(e)
