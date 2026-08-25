# Multi-User AI Face-Verified ATM Banking System
### *Secure Multi-User Banking Through Intelligent Biometric Verification*

An advanced, modern, educational software simulation of a smart **Multi-User ATM Banking System** where multiple distinct users can register accounts, enroll their individual biometric face profiles, and where **money withdrawal is strictly prohibited until the currently logged-in user's own face is biometrically verified**.

---

## 🌟 Multi-User Architecture & Key Features

1. **Multi-User Account Registration**:
   - Allows any number of users to register unique accounts.
   - Form fields: Full Name, Account Number (unique), 4-digit ATM PIN, Confirm PIN, Initial Balance, Email (optional), Phone (optional).
   - Validates input formats and prevents duplicate account numbers.
   - Salted SHA-256 PIN hashing for secure storage.

2. **User-Isolated Biometric Face Storage**:
   - Every user has their own dedicated folder in `data/registered_faces/<account_number>/`.
   - Stores multiple sample frames (`face_1.jpg`, `face_2.jpg`, ...) and the compiled feature vector `face_data.pkl`.
   - Re-registration or updating face data replaces only that specific user's records.

3. **Strict Biometric Security Gate**:
   - Money withdrawal is strictly **LOCKED** upon login.
   - Live face verification compares the camera feed **ONLY** against the logged-in user's registered records (`data/registered_faces/<logged_in_account_number>/`).
   - One user's face can **NEVER** verify or unlock another user's account.
   - Rejects 0 faces or multiple faces in the frame.

4. **Complete ATM Transactions (User-Isolated)**:
   - **Cash Withdrawal**: Preset chips (₹500, ₹1,000, ₹2,000, ₹5,000, ₹10,000, ₹20,000) and custom amount.
   - **Cash Deposit**: Instant credit with isolated balance update.
   - **Balance Inquiry**: Realistic digital debit card view.
   - **Mini Statement**: Recent 10 transactions.
   - **Full History**: Filterable (Deposit/Withdrawal), searchable, and exportable to CSV.
   - **Receipt Slips**: Instant digital receipt modal.

5. **AI / ML Transaction Risk Prediction**:
   - Scikit-Learn machine learning classification pipeline (`RandomForestClassifier`, `LogisticRegression`, `DecisionTreeClassifier`).
   - Analyzes real-time risk score (0.0 to 1.0) and flags suspicious anomalies (e.g. late-night large withdrawals, velocity spikes).

6. **Personalized Matplotlib Analytics**:
   - 6-chart transaction intelligence dashboard filtered strictly for the logged-in user.

---

## 📁 Project Structure

```text
Multi_User_AI_ATM_System/
│
├── main.py                     # Application entry point & startup validation
├── config.py                   # System configuration, paths, thresholds, and theme tokens
├── requirements.txt           # Python dependencies
├── README.md                   # System documentation and user guide
├── atm_database.db             # SQLite database (auto-generated)
│
├── data/
│   ├── registered_faces/       # Multi-user isolated biometric directories
│   │   ├── 1000000001/
│   │   │   ├── face_1.jpg
│   │   │   ├── face_2.jpg
│   │   │   ├── face_3.jpg
│   │   │   └── face_data.pkl
│   │   └── 1000000002/
│   │       ├── face_1.jpg
│   │       └── face_data.pkl
│   │
│   └── transaction_data.csv    # Synthetic dataset for transaction risk prediction
│
├── models/
│   └── fraud_detection_model.pkl # Trained Scikit-Learn risk model & scaler
│
├── exports/                    # Exported personal transaction CSVs
│
├── assets/                     # Haar cascade XML and UI assets
│   └── icons/
│
└── src/
    ├── __init__.py
    ├── database.py             # SQLite multi-user schema and CRUD methods
    ├── authentication.py       # PIN hashing, login validation, multi-user session state
    ├── user_registration.py    # New user validation & account creation pipeline
    ├── face_registration.py    # OpenCV Haar cascade face detection & user-isolated enrollment
    ├── face_verification.py    # Live biometric cosine distance verification & withdrawal unlock
    ├── transactions.py         # Deposit, withdrawal (gated), balance updates
    ├── fraud_detection.py      # ML pipeline: synthetic dataset, model benchmark & inference
    ├── analytics.py            # Matplotlib visual analytics charts embedded in Tkinter
    ├── reports.py              # Printable ATM receipts & CSV statement exporter
    └── gui.py                  # Multi-user modern dark-navy ATM interface
```

---

## 🗄️ Database Structure

### `users` Table
```sql
CREATE TABLE users (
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
);
```

### `transactions` Table
```sql
CREATE TABLE transactions (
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
);
```

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.8 to 3.14
- A working webcam / USB camera

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Application
```bash
python main.py
```

---

## 🔑 Demo Account Credentials

| Field | Value |
|---|---|
| **Account Number** | `1234567890` |
| **ATM PIN** | `1234` |
| **Account Holder** | Demo User |
| **Initial Balance** | ₹50,000.00 |

*You can also click **"Create New Account"** on the login screen to register any number of new users with their own credentials and face profiles.*

---

## 🔄 Multi-User Security Workflow

```text
               +-------------------------------+
               |     1. User Login / Reg       |
               | (Account Number + 4-Digit PIN)|
               +---------------+---------------+
                               |
                               v
               +-------------------------------+
               |      2. User Dashboard        |
               |  [Withdrawal Button LOCKED]   |
               +---------------+---------------+
                               |
                               v
               +-------------------------------+
               |     3. Face Verification      |
               | (Loads Only User's Face Data) |
               +---------------+---------------+
                               |
                +--------------+--------------+
                |                             |
        [Match Failed]                [Match Succeeded]
                |                             |
                v                             v
+-------------------------------+  +-------------------------------+
|  🔴 FACE VERIFICATION FAILED  |  |  🟢 FACE VERIFIED (UNLOCKED)  |
| - Withdrawal remains LOCKED   |  | - Withdrawal Access: UNLOCKED |
| - Balance not altered         |  | - Session authorized for user |
+-------------------------------+  +---------------+---------------+
                                                   |
                                                   v
                                   +-------------------------------+
                                   |      4. Cash Withdrawal       |
                                   | (Select Amount & Dispense)    |
                                   +-------------------------------+
```

---

## 🔒 Educational Disclaimer

> **NOTICE:**  
> This project is designed and implemented exclusively for **educational, academic, and demonstration purposes**.  
> It does not connect to any real-world banking network, card network, payment gateway, or ATM hardware.
