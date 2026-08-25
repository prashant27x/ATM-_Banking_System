"""
Face Verification module for the Multi-User AI Face-Verified ATM Banking System.
Enforces multi-user biometric security gate:
NO MONEY WITHDRAWAL WITHOUT SUCCESSFUL FACE VERIFICATION OF THE LOGGED-IN USER.
Compares live camera feed strictly against the currently logged-in account's registered biometric record.
"""

import cv2
import numpy as np
from typing import Tuple, Dict, Any, Optional
import config
from src.authentication import Session
from src.face_registration import (
    detect_faces, 
    extract_face_embedding, 
    compute_cosine_similarity, 
    load_user_face_profile
)

class VerificationResult:
    """Encapsulates the outcome of a user-specific face verification attempt."""
    def __init__(
        self,
        is_success: bool,
        status_code: str,
        message: str,
        similarity_score: float = 0.0,
        threshold: float = config.FACE_MATCH_THRESHOLD,
        face_box: Optional[Tuple[int, int, int, int]] = None
    ):
        self.is_success = is_success
        self.status_code = status_code       # 'SUCCESS', 'FAILED', 'NO_FACE', 'MULTIPLE_FACES', 'NOT_REGISTERED', 'ERROR'
        self.message = message
        self.similarity_score = similarity_score
        self.threshold = threshold
        self.face_box = face_box

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_success": self.is_success,
            "status_code": self.status_code,
            "message": self.message,
            "similarity_score": round(self.similarity_score, 4),
            "similarity_pct": f"{max(0.0, min(100.0, self.similarity_score * 100)):.1f}%",
            "threshold": self.threshold,
            "face_box": self.face_box
        }


def verify_live_face_frame(account_number: str, frame: np.ndarray) -> VerificationResult:
    """
    Perform a biometric verification check on a live webcam frame against
    the CURRENT LOGGED-IN USER'S registered face data.
    
    Security rules:
    1. Only the profile corresponding to account_number is loaded and checked.
    2. Exactly ONE face must be present in the frame (reject 0 or >1 face).
    3. Live face embedding is compared against the logged-in user's enrolled consensus vector.
    4. Cosine similarity must meet or exceed config.FACE_MATCH_THRESHOLD.
    5. Never allow one user's face to verify another user's account.
    """
    account_number = str(account_number).strip()
    if frame is None or frame.size == 0:
        return VerificationResult(
            is_success=False,
            status_code="ERROR",
            message="Invalid video feed or empty camera frame received."
        )

    # 1. Load registered profile exclusively for the current account
    profile = load_user_face_profile(account_number)
    if not profile:
        return VerificationResult(
            is_success=False,
            status_code="NOT_REGISTERED",
            message="No registered face record found for this account.\nPlease complete Face Registration before withdrawing money."
        )

    # 2. Detect faces in live frame
    faces = detect_faces(frame)

    if len(faces) == 0:
        return VerificationResult(
            is_success=False,
            status_code="NO_FACE",
            message="No face detected in camera view.\nPlease position your face clearly in the center of the frame."
        )

    if len(faces) > 1:
        return VerificationResult(
            is_success=False,
            status_code="MULTIPLE_FACES",
            message="Multiple faces detected in frame!\nFor security, only the logged-in account holder must appear in view."
        )

    # Exactly one face detected
    x, y, w, h = faces[0]
    face_crop = frame[y:y+h, x:x+w]

    # 3. Extract live face embedding
    live_embedding = extract_face_embedding(face_crop)
    if live_embedding is None:
        return VerificationResult(
            is_success=False,
            status_code="FAILED",
            message="Could not extract reliable biometric features. Please adjust lighting and face camera directly.",
            face_box=(x, y, w, h)
        )

    # 4. Compare strictly against logged-in user's stored embeddings
    registered_embedding = profile["mean_embedding"]
    similarity = compute_cosine_similarity(live_embedding, registered_embedding)

    if "sample_embeddings" in profile and profile["sample_embeddings"]:
        sample_sims = [compute_cosine_similarity(live_embedding, s_emb) for s_emb in profile["sample_embeddings"]]
        max_sample_sim = max(sample_sims)
        similarity = 0.6 * similarity + 0.4 * max_sample_sim

    is_verified = (similarity >= config.FACE_MATCH_THRESHOLD)

    if is_verified:
        # Unlock session withdrawal rights for the active user
        Session.set_face_verified(True)
        return VerificationResult(
            is_success=True,
            status_code="SUCCESS",
            message=(
                "FACE VERIFIED SUCCESSFULLY\n\n"
                f"Identity: Account {account_number}\n"
                "Status: VERIFIED\n"
                f"Biometric Match: {similarity*100:.1f}%\n\n"
                "Withdrawal Access: UNLOCKED"
            ),
            similarity_score=similarity,
            face_box=(x, y, w, h)
        )
    else:
        # Keep session locked
        Session.set_face_verified(False)
        return VerificationResult(
            is_success=False,
            status_code="FAILED",
            message=(
                "FACE VERIFICATION FAILED\n\n"
                "The detected face does not match the registered face for this account.\n"
                f"(Match: {similarity*100:.1f}%, Required: {config.FACE_MATCH_THRESHOLD*100:.0f}%)\n\n"
                "Withdrawal Access: LOCKED"
            ),
            similarity_score=similarity,
            face_box=(x, y, w, h)
        )
