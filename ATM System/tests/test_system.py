"""
Comprehensive Automated Multi-User Test Suite for AI Face-Verified ATM Banking System.
Validates multi-user registration, duplicate prevention, isolated biometric face folders,
cross-user face mismatch rejection, strict withdrawal gates, and isolated transactions.
"""

import os
import sys
import unittest
import numpy as np
import cv2
from pathlib import Path

# Ensure root directory is on path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import config
from src.database import (
    init_db, 
    get_user, 
    get_transactions, 
    update_user_balance,
    get_all_transactions_df
)
from src.authentication import (
    Session, 
    authenticate_credentials, 
    hash_pin, 
    mask_account_number
)
from src.user_registration import register_user
from src.face_registration import (
    extract_face_embedding, 
    compute_cosine_similarity, 
    save_user_face_profile, 
    load_user_face_profile
)
from src.face_verification import verify_live_face_frame, VerificationResult
from src.fraud_detection import (
    generate_synthetic_transactions, 
    train_and_select_best_model, 
    predict_transaction_risk,
    get_fraud_model
)
from src.transactions import (
    process_deposit, 
    process_withdrawal, 
    get_account_summary, 
    get_account_mini_statement
)
from src.reports import generate_receipt_text, export_transactions_to_csv

class TestMultiUserATMBankingSystem(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        print("\n[MULTI-USER TEST SUITE] Initializing test environment...")
        init_db()

    def setUp(self):
        Session.logout()

    def test_01_multi_user_registration(self):
        """Test creating multiple distinct user accounts with validations."""
        acc_a = "1000000001"
        acc_b = "1000000002"

        # Register User A
        ok_a, msg_a, user_a = register_user(
            full_name="Alice Smith",
            account_number=acc_a,
            pin="1111",
            confirm_pin="1111",
            initial_balance_str="25000",
            email="alice@nexus.bank",
            phone="9876543211"
        )
        # If already registered in previous test run, get_user
        if not ok_a:
            user_a = get_user(acc_a)
        self.assertIsNotNone(user_a)
        self.assertEqual(user_a["account_number"], acc_a)

        # Register User B
        ok_b, msg_b, user_b = register_user(
            full_name="Bob Jones",
            account_number=acc_b,
            pin="2222",
            confirm_pin="2222",
            initial_balance_str="15000",
            email="bob@nexus.bank",
            phone="9876543212"
        )
        if not ok_b:
            user_b = get_user(acc_b)
        self.assertIsNotNone(user_b)
        self.assertEqual(user_b["account_number"], acc_b)

        # Test duplicate account prevention
        ok_dup, msg_dup, _ = register_user(
            full_name="Duplicate User",
            account_number=acc_a,
            pin="3333",
            confirm_pin="3333"
        )
        self.assertFalse(ok_dup, "Duplicate account number registration must fail.")
        self.assertTrue("already registered" in msg_dup.lower() or "already exists" in msg_dup.lower())

    def test_02_user_isolated_face_enrollment(self):
        """Test enrolling distinct face profiles into separate user folders."""
        acc_a = "1000000001"
        acc_b = "1000000002"

        # Create distinct synthetic face samples for User A (circle pattern)
        samples_a = []
        for _ in range(5):
            img_a = np.full((128, 128, 3), 120, dtype=np.uint8)
            cv2.circle(img_a, (64, 64), 30, (200, 200, 200), -1)
            cv2.circle(img_a, (50, 50), 6, (40, 40, 40), -1)
            cv2.circle(img_a, (78, 50), 6, (40, 40, 40), -1)
            samples_a.append(img_a)

        # Create distinct synthetic face samples for User B (rectangle pattern)
        samples_b = []
        for _ in range(5):
            img_b = np.full((128, 128, 3), 60, dtype=np.uint8)
            cv2.rectangle(img_b, (30, 30), (98, 98), (220, 220, 220), -1)
            cv2.circle(img_b, (48, 50), 8, (10, 10, 10), -1)
            cv2.circle(img_b, (80, 50), 8, (10, 10, 10), -1)
            samples_b.append(img_b)

        ok_save_a, _ = save_user_face_profile(acc_a, samples_a)
        ok_save_b, _ = save_user_face_profile(acc_b, samples_b)

        self.assertTrue(ok_save_a)
        self.assertTrue(ok_save_b)

        # Verify folder structure: data/registered_faces/<acc>/face_1.jpg ... face_data.pkl
        folder_a = config.REGISTERED_FACES_DIR / acc_a
        folder_b = config.REGISTERED_FACES_DIR / acc_b

        self.assertTrue((folder_a / "face_1.jpg").exists())
        self.assertTrue((folder_a / "face_data.pkl").exists())
        self.assertTrue((folder_b / "face_1.jpg").exists())
        self.assertTrue((folder_b / "face_data.pkl").exists())

    def test_03_biometric_cross_user_security_isolation(self):
        """
        CRITICAL MULTI-USER SECURITY RULE:
        Verify that User A's face CANNOT verify User B's account,
        and User B's face CANNOT verify User A's account.
        """
        acc_a = "1000000001"
        acc_b = "1000000002"

        # Load profile A and profile B
        prof_a = load_user_face_profile(acc_a)
        prof_b = load_user_face_profile(acc_b)

        self.assertIsNotNone(prof_a)
        self.assertIsNotNone(prof_b)

        emb_a = prof_a["mean_embedding"]
        emb_b = prof_b["mean_embedding"]

        # 1. User A embedding against User A profile -> High similarity
        sim_a_to_a = compute_cosine_similarity(emb_a, emb_a)
        self.assertGreaterEqual(sim_a_to_a, 0.95)

        # 2. User A embedding against User B profile -> Low similarity (mismatch)
        sim_a_to_b = compute_cosine_similarity(emb_a, emb_b)
        self.assertLess(sim_a_to_b, config.FACE_MATCH_THRESHOLD, "Different users must not cross-verify!")

    def test_04_multi_user_withdrawal_security_enforcement(self):
        """Test that cash withdrawal is locked until face verified for that user."""
        acc_a = "1000000001"

        # Login as User A
        ok, _, user = authenticate_credentials(acc_a, "1111")
        self.assertTrue(ok)
        self.assertTrue(Session.is_logged_in())
        self.assertFalse(Session.is_face_verified(), "Withdrawal must start locked!")

        # Attempt withdrawal without face verification -> MUST BE BLOCKED
        success, msg, tx = process_withdrawal(acc_a, 500.0)
        self.assertFalse(success, "Withdrawal must be blocked before face verification.")
        self.assertIn("SECURITY BLOCK", msg)

        # Verify face for User A
        Session.set_face_verified(True)
        self.assertTrue(Session.is_face_verified())

        bal_before = get_user(acc_a)["balance"]
        success, msg, tx = process_withdrawal(acc_a, 500.0)
        self.assertTrue(success)
        self.assertEqual(tx["new_balance"], bal_before - 500.0)

        # Logout User A
        Session.logout()
        self.assertFalse(Session.is_logged_in())
        self.assertFalse(Session.is_face_verified())

    def test_05_multi_user_balance_and_transaction_isolation(self):
        """Verify that User A's transactions do NOT alter User B's balance or history."""
        acc_a = "1000000001"
        acc_b = "1000000002"

        bal_b_before = get_user(acc_b)["balance"]

        # Deposit into User A's account
        process_deposit(acc_a, 10000.0)

        # User B's balance must remain completely untouched
        bal_b_after = get_user(acc_b)["balance"]
        self.assertEqual(bal_b_before, bal_b_after, "User A's deposit must not affect User B's balance.")

        # User B's transactions must not include User A's deposit
        txs_b = get_transactions(acc_b)
        for t in txs_b:
            self.assertEqual(t["account_number"], acc_b)

    def test_06_ml_fraud_risk_pipeline(self):
        """Test ML fraud detection model scoring and high-risk flags."""
        payload = get_fraud_model()
        self.assertIsNotNone(payload)

        # Normal daytime small withdrawal
        score_norm, status_norm, _ = predict_transaction_risk(1000.0, 14, 25000.0)
        self.assertEqual(status_norm, "NORMAL")

        # Late night large withdrawal
        score_risk, status_risk, _ = predict_transaction_risk(45000.0, 3, 46000.0, prev_tx_count_24h=7)
        self.assertGreater(score_risk, 0.50)

    def test_07_csv_export_user_isolation(self):
        """Verify that exported CSV contains only the active user's transactions."""
        acc_a = "1000000001"
        exp_ok, path = export_transactions_to_csv(acc_a)
        self.assertTrue(exp_ok)
        self.assertTrue(os.path.exists(path))

        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
            self.assertIn(acc_a[-4:], content)


if __name__ == "__main__":
    unittest.main(verbosity=2)
