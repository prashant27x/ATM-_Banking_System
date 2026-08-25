"""
Face Registration module for the Multi-User AI Face-Verified ATM Banking System.
Handles Haar Cascade face detection, spatial LBP/HOG feature extraction,
multi-sample dataset collection, and user-isolated face profile persistence.
"""

import os
import shutil
import cv2
import joblib
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import config
from src.database import update_face_registration

# Load Haar Cascade Classifier
CASCADE_FILE = str(config.HAAR_CASCADE_PATH)
if not os.path.exists(CASCADE_FILE):
    cv2_cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    if os.path.exists(cv2_cascade):
        CASCADE_FILE = cv2_cascade

face_cascade = cv2.CascadeClassifier(CASCADE_FILE)

def detect_faces(frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """
    Detect all faces in a given BGR camera frame.
    Returns list of bounding boxes (x, y, w, h).
    """
    if frame is None or frame.size == 0:
        return []
    
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.15,
        minNeighbors=5,
        minSize=config.FACE_MIN_SIZE,
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    return [tuple(box) for box in faces]

def extract_lbp(gray_patch: np.ndarray) -> np.ndarray:
    """Compute Local Binary Pattern (LBP) matrix for a grayscale patch."""
    h, w = gray_patch.shape
    lbp = np.zeros((h - 2, w - 2), dtype=np.uint8)
    center = gray_patch[1:-1, 1:-1]
    
    lbp |= ((gray_patch[0:-2, 0:-2] >= center) << 7).astype(np.uint8)
    lbp |= ((gray_patch[0:-2, 1:-1] >= center) << 6).astype(np.uint8)
    lbp |= ((gray_patch[0:-2, 2:] >= center) << 5).astype(np.uint8)
    lbp |= ((gray_patch[1:-1, 2:] >= center) << 4).astype(np.uint8)
    lbp |= ((gray_patch[2:, 2:] >= center) << 3).astype(np.uint8)
    lbp |= ((gray_patch[2:, 1:-1] >= center) << 2).astype(np.uint8)
    lbp |= ((gray_patch[2:, 0:-2] >= center) << 1).astype(np.uint8)
    lbp |= ((gray_patch[1:-1, 0:-2] >= center) << 0).astype(np.uint8)
    
    return lbp

def extract_face_embedding(face_bgr_or_gray: np.ndarray) -> Optional[np.ndarray]:
    """
    Extract a normalized, rotation/illumination-resistant 1D feature vector
    from a cropped face region using spatial grid LBP and gradient histograms.
    """
    if face_bgr_or_gray is None or face_bgr_or_gray.size == 0:
        return None
    
    if len(face_bgr_or_gray.shape) == 3:
        gray = cv2.cvtColor(face_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    else:
        gray = face_bgr_or_gray.copy()
        
    gray = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    
    grid_size = 4
    cell_h, cell_w = 128 // grid_size, 128 // grid_size
    feature_parts = []
    
    # 1. Intensity distribution across cells
    for r in range(grid_size):
        for c in range(grid_size):
            cell = gray[r*cell_h:(r+1)*cell_h, c*cell_w:(c+1)*cell_w]
            hist, _ = np.histogram(cell, bins=16, range=(0, 256))
            feature_parts.append(hist)
            
    # 2. Local Binary Pattern across spatial cells
    lbp_map = extract_lbp(gray)
    lbp_h, lbp_w = lbp_map.shape
    lbp_cell_h, lbp_cell_w = lbp_h // grid_size, lbp_w // grid_size
    
    for r in range(grid_size):
        for c in range(grid_size):
            cell_lbp = lbp_map[r*lbp_cell_h:(r+1)*lbp_cell_h, c*lbp_cell_w:(c+1)*lbp_cell_w]
            lbp_hist, _ = np.histogram(cell_lbp, bins=32, range=(0, 256))
            feature_parts.append(lbp_hist)
            
    # 3. Sobel Gradient Magnitude & Direction Features
    sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(sobelx, sobely, angleInDegrees=True)
    
    for r in range(grid_size):
        for c in range(grid_size):
            cell_ang = ang[r*cell_h:(r+1)*cell_h, c*cell_w:(c+1)*cell_w]
            cell_mag = mag[r*cell_h:(r+1)*cell_h, c*cell_w:(c+1)*cell_w]
            ang_hist, _ = np.histogram(cell_ang, bins=8, range=(0, 360), weights=cell_mag)
            feature_parts.append(ang_hist)
            
    raw_vector = np.concatenate(feature_parts).astype(np.float32)
    
    norm = np.linalg.norm(raw_vector)
    if norm > 0:
        return raw_vector / norm
    return raw_vector

def compute_cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Calculate cosine similarity between two unit feature vectors (scale: 0.0 to 1.0)."""
    if vec1 is None or vec2 is None:
        return 0.0
    dot = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    similarity = float(dot / (norm1 * norm2))
    return max(0.0, min(1.0, similarity))

def save_user_face_profile(account_number: str, samples: List[np.ndarray]) -> Tuple[bool, str]:
    """
    Process collected face samples for a specific user account.
    Saves samples as face_1.jpg, face_2.jpg, ... and serialized profile as face_data.pkl
    in data/registered_faces/<account_number>/.
    """
    account_number = str(account_number).strip()
    if not samples or len(samples) < config.FACE_SAMPLES_REQUIRED:
        return False, f"Insufficient face samples collected. Please capture at least {config.FACE_SAMPLES_REQUIRED} clear samples."
    
    user_face_dir = config.REGISTERED_FACES_DIR / account_number
    user_face_dir.mkdir(parents=True, exist_ok=True)
    
    # Clean previous sample images if updating
    for existing_file in user_face_dir.glob("face_*.jpg"):
        try:
            existing_file.unlink()
        except Exception:
            pass

    embeddings = []
    saved_count = 0
    
    for i, face_img in enumerate(samples[:config.FACE_SAMPLES_REQUIRED]):
        emb = extract_face_embedding(face_img)
        if emb is not None:
            embeddings.append(emb)
            # Save cropped sample image as face_1.jpg, face_2.jpg ...
            sample_path = user_face_dir / f"face_{i+1}.jpg"
            cv2.imwrite(str(sample_path), face_img)
            saved_count += 1
            
    if not embeddings or len(embeddings) < config.FACE_SAMPLES_REQUIRED:
        return False, "Failed to extract valid biometric features from all captured samples."
    
    # Compute mean consensus embedding vector
    avg_embedding = np.mean(embeddings, axis=0)
    avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
    
    # Save serialized profile as face_data.pkl
    model_payload = {
        "account_number": account_number,
        "sample_count": len(embeddings),
        "mean_embedding": avg_embedding,
        "sample_embeddings": embeddings,
        "timestamp": cv2.getTickCount()
    }
    
    vector_file = user_face_dir / "face_data.pkl"
    joblib.dump(model_payload, str(vector_file))
    
    # Update SQLite database
    update_face_registration(account_number, str(user_face_dir), registered=True)
    
    return True, f"Face successfully registered for Account {account_number} with {saved_count} validated samples."

def load_user_face_profile(account_number: str) -> Optional[Dict[str, Any]]:
    """
    Load serialized face embedding profile exclusively for the specified account number.
    Ensures strict user isolation (checks face_data.pkl or legacy face_profile.pkl).
    """
    account_number = str(account_number).strip()
    user_face_dir = config.REGISTERED_FACES_DIR / account_number
    vector_file = user_face_dir / "face_data.pkl"
    
    if not vector_file.exists():
        legacy_file = user_face_dir / "face_profile.pkl"
        if legacy_file.exists():
            vector_file = legacy_file
        else:
            return None
    
    try:
        data = joblib.load(str(vector_file))
        # Verify account identity inside payload
        if data.get("account_number") == account_number:
            return data
        return None
    except Exception as e:
        print(f"Error loading face profile for account {account_number}: {e}")
        return None
