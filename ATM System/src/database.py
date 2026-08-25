"""
Database management module for the Multi-User AI Face-Verified ATM Banking System.
Handles SQLite schema creation, connections, multi-user profiles, and isolated transaction logs.
"""

import sqlite3
import hashlib
import uuid
from datetime import datetime
from contextlib import contextmanager
from typing import Optional, List, Dict, Any, Tuple
import config

def hash_pin(pin: str) -> str:
    """Hash PIN using SHA-256 with standard security salt."""
    salt = "ATM_SECURITY_SALT_2026"
    return hashlib.sha256((salt + str(pin)).encode('utf-8')).hexdigest()

@contextmanager
def db_session():
    """Context manager for SQLite connections ensuring clean commit and close."""
    conn = sqlite3.connect(str(config.DATABASE_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()

def init_db() -> None:
    """Initialize database tables and create demo account if users table is empty."""
    with db_session() as conn:
        cursor = conn.cursor()
        
        # Check existing table schema
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='users'")
        table_exists = cursor.fetchone() is not None
        
        if table_exists:
            cursor.execute("PRAGMA table_info(users)")
            existing_cols = [row[1] for row in cursor.fetchall()]
            
            # If old schema without full_name exists, migrate cleanly to new schema
            if "full_name" not in existing_cols:
                cursor.execute("""
                    CREATE TABLE users_new (
                        user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                        full_name TEXT NOT NULL,
                        account_number TEXT UNIQUE NOT NULL,
                        pin_hash TEXT NOT NULL,
                        balance REAL NOT NULL DEFAULT 0.0,
                        email TEXT DEFAULT '',
                        phone TEXT DEFAULT '',
                        face_registered INTEGER NOT NULL DEFAULT 0,
                        face_folder_path TEXT DEFAULT '',
                        registration_date TEXT NOT NULL
                    )
                """)
                # Copy data from old users table
                cursor.execute("""
                    INSERT INTO users_new (full_name, account_number, pin_hash, balance, face_registered, face_folder_path, registration_date)
                    SELECT name, account_number, pin_hash, balance, face_registered, face_data_path, created_at
                    FROM users
                """)
                cursor.execute("DROP TABLE users")
                cursor.execute("ALTER TABLE users_new RENAME TO users")
        else:
            # Create users table with full multi-user schema
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    full_name TEXT NOT NULL,
                    account_number TEXT UNIQUE NOT NULL,
                    pin_hash TEXT NOT NULL,
                    balance REAL NOT NULL DEFAULT 0.0,
                    email TEXT DEFAULT '',
                    phone TEXT DEFAULT '',
                    face_registered INTEGER NOT NULL DEFAULT 0,
                    face_folder_path TEXT DEFAULT '',
                    registration_date TEXT NOT NULL
                )
            """)
        
        # Create transactions table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                transaction_id TEXT PRIMARY KEY,
                account_number TEXT NOT NULL,
                transaction_type TEXT NOT NULL,
                amount REAL NOT NULL,
                date TEXT NOT NULL,
                time TEXT NOT NULL,
                balance_after REAL NOT NULL,
                risk_score REAL NOT NULL DEFAULT 0.0,
                risk_status TEXT NOT NULL DEFAULT 'NORMAL',
                description TEXT DEFAULT '',
                FOREIGN KEY (account_number) REFERENCES users (account_number)
            )
        """)
        conn.commit()

    # Seed demo user if no users exist
    seed_demo_user_if_needed()

def seed_demo_user_if_needed() -> None:
    """Seed the default demo user if the users table is empty."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) FROM users")
        count = cursor.fetchone()[0]
        
        if count == 0:
            pin_hashed = hash_pin(config.DEMO_PIN)
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            face_folder = str(config.REGISTERED_FACES_DIR / config.DEMO_ACCOUNT_NUMBER)
            cursor.execute("""
                INSERT INTO users (
                    full_name, account_number, pin_hash, balance, email, phone, 
                    face_registered, face_folder_path, registration_date
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
            """, (
                config.DEMO_USER_NAME, 
                config.DEMO_ACCOUNT_NUMBER, 
                pin_hashed, 
                config.DEMO_INITIAL_BALANCE,
                "demo.user@nexusbank.local",
                "9876543210",
                face_folder,
                now
            ))
            
            # Initial sample transactions for demo user
            initial_txs = [
                ("TXN-" + uuid.uuid4().hex[:8].upper(), config.DEMO_ACCOUNT_NUMBER, "DEPOSIT", 30000.0, 
                 datetime.now().strftime("%Y-%m-%d"), "09:15:00", 30000.0, 0.05, "NORMAL", "Initial Account Opening Deposit"),
                ("TXN-" + uuid.uuid4().hex[:8].upper(), config.DEMO_ACCOUNT_NUMBER, "DEPOSIT", 25000.0, 
                 datetime.now().strftime("%Y-%m-%d"), "11:30:00", 55000.0, 0.08, "NORMAL", "Salary Transfer Deposit"),
                ("TXN-" + uuid.uuid4().hex[:8].upper(), config.DEMO_ACCOUNT_NUMBER, "WITHDRAWAL", 5000.0, 
                 datetime.now().strftime("%Y-%m-%d"), "14:45:00", 50000.0, 0.12, "NORMAL", "ATM Cash Withdrawal")
            ]
            
            cursor.executemany("""
                INSERT INTO transactions (transaction_id, account_number, transaction_type, amount, date, time, balance_after, risk_score, risk_status, description)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, initial_txs)
            
            conn.commit()

def get_user(account_number: str) -> Optional[Dict[str, Any]]:
    """Retrieve user record by unique account number."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE account_number = ?", (str(account_number).strip(),))
        row = cursor.fetchone()
        return dict(row) if row else None

def get_user_by_id(user_id: int) -> Optional[Dict[str, Any]]:
    """Retrieve user record by user_id."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM users WHERE user_id = ?", (user_id,))
        row = cursor.fetchone()
        return dict(row) if row else None

def create_user_account(
    full_name: str, 
    account_number: str, 
    pin: str, 
    initial_balance: float = 0.0,
    email: str = "",
    phone: str = ""
) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
    """
    Create a new user account in SQLite database.
    Ensures uniqueness of account number and formats user face folder.
    """
    account_number = str(account_number).strip()
    full_name = str(full_name).strip()
    email = str(email).strip()
    phone = str(phone).strip()

    if get_user(account_number) is not None:
        return False, f"Account number '{account_number}' already exists in our system.", None

    pin_hashed = hash_pin(pin)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    face_folder = str(config.REGISTERED_FACES_DIR / account_number)

    try:
        with db_session() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO users (
                    full_name, account_number, pin_hash, balance, email, phone, 
                    face_registered, face_folder_path, registration_date
                ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?)
            """, (full_name, account_number, pin_hashed, initial_balance, email, phone, face_folder, now))
            
            # Record initial deposit if initial balance > 0
            if initial_balance > 0:
                tx_id = f"TXN-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
                tx_date = datetime.now().strftime("%Y-%m-%d")
                tx_time = datetime.now().strftime("%H:%M:%S")
                cursor.execute("""
                    INSERT INTO transactions (
                        transaction_id, account_number, transaction_type, 
                        amount, date, time, balance_after, risk_score, risk_status, description
                    ) VALUES (?, ?, 'DEPOSIT', ?, ?, ?, ?, 0.02, 'NORMAL', 'Initial Account Opening Deposit')
                """, (tx_id, account_number, initial_balance, tx_date, tx_time, initial_balance))

            conn.commit()

        user = get_user(account_number)
        return True, "Account registered successfully.", user
    except sqlite3.IntegrityError as e:
        return False, f"Account creation failed: {e}", None

def update_user_balance(account_number: str, new_balance: float) -> bool:
    """Update user account balance atomically."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("UPDATE users SET balance = ? WHERE account_number = ?", (new_balance, str(account_number).strip()))
        conn.commit()
        return cursor.rowcount > 0

def update_face_registration(account_number: str, face_folder_path: str, registered: bool = True) -> bool:
    """Update face registration status and folder path for a user."""
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            UPDATE users 
            SET face_registered = ?, face_folder_path = ? 
            WHERE account_number = ?
        """, (1 if registered else 0, face_folder_path, str(account_number).strip()))
        conn.commit()
        return cursor.rowcount > 0

def record_transaction(
    account_number: str,
    transaction_type: str,
    amount: float,
    balance_after: float,
    risk_score: float = 0.0,
    risk_status: str = "NORMAL",
    description: str = ""
) -> str:
    """Record a transaction and return the generated transaction ID."""
    tx_id = f"TXN-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    now = datetime.now()
    tx_date = now.strftime("%Y-%m-%d")
    tx_time = now.strftime("%H:%M:%S")
    
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO transactions (
                transaction_id, account_number, transaction_type, 
                amount, date, time, balance_after, risk_score, risk_status, description
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (tx_id, str(account_number).strip(), transaction_type, amount, tx_date, tx_time, balance_after, risk_score, risk_status, description))
        conn.commit()
        
    return tx_id

def get_transactions(
    account_number: str, 
    limit: Optional[int] = None,
    tx_type: Optional[str] = None,
    search_query: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Retrieve isolated transaction history for a specific account."""
    query = "SELECT * FROM transactions WHERE account_number = ?"
    params: List[Any] = [str(account_number).strip()]
    
    if tx_type and tx_type.upper() != "ALL":
        query += " AND transaction_type = ?"
        params.append(tx_type.upper())
        
    if search_query:
        query += " AND (transaction_id LIKE ? OR description LIKE ? OR risk_status LIKE ?)"
        pattern = f"%{search_query}%"
        params.extend([pattern, pattern, pattern])
        
    query += " ORDER BY date DESC, time DESC"
    
    if limit:
        query += f" LIMIT {int(limit)}"
        
    with db_session() as conn:
        cursor = conn.cursor()
        cursor.execute(query, params)
        rows = cursor.fetchall()
        return [dict(r) for r in rows]

def get_all_transactions_df(account_number: Optional[str] = None):
    """Retrieve isolated transactions as a Pandas DataFrame for user analytics."""
    import pandas as pd
    with db_session() as conn:
        if account_number:
            query = "SELECT * FROM transactions WHERE account_number = ? ORDER BY date ASC, time ASC"
            df = pd.read_sql_query(query, conn, params=(str(account_number).strip(),))
        else:
            query = "SELECT * FROM transactions ORDER BY date ASC, time ASC"
            df = pd.read_sql_query(query, conn)
    return df
