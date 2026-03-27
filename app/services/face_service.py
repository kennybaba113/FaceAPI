import numpy as np
from deepface import DeepFace
import os
import json
from app.database import get_db
import cv2
import traceback

# ---------------- Settings ----------------
MODEL = "Facenet512"
COSINE_THRESHOLD = 0.45  # similarity threshold
MIN_FACE_SIZE = 80       # min face size in pixels

# Paths
IMAGE_FOLDER = r"C:/xampp/htdocs/uniosun-CBT/uploads/students"
DEBUG_FOLDER = r"C:/xampp/htdocs/uniosun-CBT/debug_captures"
os.makedirs(DEBUG_FOLDER, exist_ok=True)

# ---------------- Utility: Normalize & enhance image ----------------
def normalize_image(img_cv):
    # Convert to gray and equalize histogram
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    # Auto brightness/contrast correction
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)

    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

# ---------------- Generate embedding ----------------
def generate_embedding(image_path: str, normalize: bool = True):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    try:
        img_cv = cv2.imread(image_path)
        if img_cv is None:
            raise RuntimeError("Image unreadable by OpenCV")

        if normalize:
            img_cv = normalize_image(img_cv)

        rep = DeepFace.represent(
            img_path=img_cv,
            model_name=MODEL,
            enforce_detection=False,   # ✅ allow partial/blur faces
            detector_backend="opencv",
            align=True
        )
        embedding = rep[0]["embedding"]
        print(f"[DEBUG] Embedding generated for {os.path.basename(image_path)}. Length: {len(embedding)}")
        return embedding
    except Exception:
        traceback_str = traceback.format_exc()
        print(f"[ERROR] Failed to generate embedding for {image_path}:\n{traceback_str}")
        raise RuntimeError(f"Failed to generate embedding for {image_path}. See logs.")

# ---------------- Verify faces with multiple frames ----------------
def verify_faces_multiple(frames_paths: list, stored_embedding: list, normalize=True):
    """
    frames_paths: list of image paths from webcam
    stored_embedding: student embedding from DB
    Returns: match(bool), avg_similarity(float), liveness_score(float)
    """
    similarities = []
    liveness_count = 0
    prev_embedding = None

    stored_embedding = np.array(stored_embedding)

    for idx, path in enumerate(frames_paths):
        try:
            embedding = np.array(generate_embedding(path, normalize=normalize))

            # ---------- similarity ----------
            cos_sim = np.dot(embedding, stored_embedding) / (
                np.linalg.norm(embedding) * np.linalg.norm(stored_embedding)
            )
            similarities.append(cos_sim)

            # ---------- liveness: check movement ----------
            if prev_embedding is not None:
                delta = np.linalg.norm(embedding - prev_embedding)
                if delta > 0.04:  # natural movement threshold
                    liveness_count += 1

            prev_embedding = embedding

            print(f"[DEBUG] Frame {idx+1}: CosSim={cos_sim:.4f}, LivenessFrames={liveness_count}")

        except Exception as e:
            # Skip frames that fail (blur, poor light, partial face)
            print(f"[WARNING] Frame {idx+1} failed: {e}")
            continue

    if not similarities:
        raise RuntimeError("All frames failed during verification")

    avg_similarity = float(np.mean(similarities))
    successful_frames = max(len(similarities), 1)

    # realistic liveness score
    liveness_score = min(1.0, liveness_count / 3)

    match = avg_similarity > COSINE_THRESHOLD

    print(
        f"[DEBUG] Verification complete: "
        f"Avg Cosine={avg_similarity:.4f}, "
        f"Threshold={COSINE_THRESHOLD}, "
        f"Match={match}, "
        f"Liveness={liveness_score:.2f}"
    )

    return match, avg_similarity, liveness_score


# ---------------- Auto-generate embeddings ----------------
def generate_embeddings_from_folder():
    if not os.path.exists(IMAGE_FOLDER):
        print(f"[WARNING] Student images folder not found: {IMAGE_FOLDER}")
        return

    db = get_db()
    cursor = db.cursor(dictionary=True)

    for filename in os.listdir(IMAGE_FOLDER):
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        matric_number = os.path.splitext(filename)[0].replace("_", "/")
        file_path = os.path.join(IMAGE_FOLDER, filename)

        # Skip if embedding exists
        try:
            cursor.execute("SELECT face_embedding FROM students WHERE matric_number=%s", (matric_number,))
            row = cursor.fetchone()
            if row and row["face_embedding"]:
                continue
        except Exception:
            print(f"[ERROR] DB fetch failed for {matric_number}:\n{traceback.format_exc()}")
            continue

        # Generate embedding
        try:
            embedding = generate_embedding(file_path)
        except Exception:
            print(f"[ERROR] Could not generate embedding for {matric_number}:\n{traceback.format_exc()}")
            continue

        # Save embedding
        try:
            cursor.execute(
                "UPDATE students SET face_embedding=%s WHERE matric_number=%s",
                (json.dumps(embedding), matric_number)
            )
            db.commit()
            print(f"[INFO] Embedding generated and saved for {matric_number}")
        except Exception:
            print(f"[ERROR] DB update failed for {matric_number}:\n{traceback.format_exc()}")
            continue

    cursor.close()
    db.close()
    print("[INFO] Auto-generation of embeddings completed.")
