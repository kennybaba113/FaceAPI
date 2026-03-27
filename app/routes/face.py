from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.database import get_db
from app.services.face_service import generate_embedding, verify_faces_multiple
import base64
import json
import os
import uuid
import cv2
import numpy as np
import traceback

router = APIRouter(prefix="/face", tags=["Face"])

# ---------------------- Folders ----------------------
IMAGE_FOLDER = r"C:/xampp/htdocs/uniosun-CBT/uploads/students"
DEBUG_FOLDER = r"C:/xampp/htdocs/uniosun-CBT/debug_captures"
os.makedirs(DEBUG_FOLDER, exist_ok=True)

# ---------------------- Pydantic Models ----------------------
class FaceRegisterRequest(BaseModel):
    matric_number: str

class FaceVerifyLiveRequest(BaseModel):
    matric_number: str
    frames: list[str]  # list of base64 images for liveness

# ================= REGISTER SINGLE FACE =================
@router.post("/register")
def register_face(payload: FaceRegisterRequest):
    matric = payload.matric_number
    file_name = matric.replace("/", "_") + ".jpg"
    image_path = os.path.join(IMAGE_FOLDER, file_name)

    if not os.path.exists(image_path):
        raise HTTPException(status_code=404, detail="Stored face image not found")

    try:
        embedding = generate_embedding(image_path)
    except Exception:
        print(f"[ERROR] Failed to generate embedding for {matric}:\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Failed to generate embedding for {matric}. Check logs.")

    try:
        db = get_db()
        cur = db.cursor()
        cur.execute(
            "UPDATE students SET face_embedding=%s WHERE matric_number=%s",
            (json.dumps(embedding), matric)
        )
        db.commit()
        cur.close()
        db.close()
    except Exception:
        print(f"[ERROR] DB error for {matric}:\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Database error saving embedding for {matric}")

    print(f"[INFO] Embedding generated and saved for {matric}")
    return {"status": "SUCCESS", "message": f"Embedding generated for {matric}"}

@router.post("/verify_live")
def verify_face_live(payload: FaceVerifyLiveRequest):
    matric = payload.matric_number
    frames_b64 = payload.frames

    if not matric or not frames_b64 or len(frames_b64) < 3:
        raise HTTPException(status_code=400, detail="Missing matric_number or insufficient frames")

    # ---------------- Fetch stored embedding ----------------
    try:
        db = get_db()
        cur = db.cursor(dictionary=True)
        cur.execute("SELECT face_embedding FROM students WHERE matric_number=%s", (matric,))
        row = cur.fetchone()
        cur.close()
        db.close()
    except Exception:
        print(f"[ERROR] DB fetch failed for {matric}:\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail="Database error fetching embedding")

    if not row or not row["face_embedding"]:
        raise HTTPException(status_code=404, detail="Face not registered")

    stored_embedding = np.array(json.loads(row["face_embedding"]))

    # ---------------- Decode base64 frames ----------------
    frame_paths = []
    for idx, frame_b64 in enumerate(frames_b64):
        try:
            if "," in frame_b64:
                frame_b64 = frame_b64.split(",")[1]

            image_bytes = base64.b64decode(frame_b64)
            filename = f"{matric.replace('/', '_')}_{uuid.uuid4().hex}.jpg"
            image_path = os.path.join(DEBUG_FOLDER, filename)

            with open(image_path, "wb") as f:
                f.write(image_bytes)

            frame_paths.append(image_path)

        except Exception:
            print(f"[WARNING] Failed to decode frame {idx} for {matric}")
            continue

    if len(frame_paths) < 2:
        raise HTTPException(status_code=400, detail="Too few valid frames")

    # ---------------- Face verification ----------------
    try:
        match, avg_similarity, liveness_score = verify_faces_multiple(
            frame_paths,
            stored_embedding
        )
    except Exception:
        print(f"[ERROR] Verification failed for {matric}:\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail="Face verification failed")

    # ---------------- Response logic ----------------
    if not match:
        status = "NO_MATCH"
    elif liveness_score < 0.5:
        status = "LOW_LIVENESS"
    else:
        status = "MATCH"

    print(
        f"[INFO] Verification for {matric}: "
        f"Status={status}, "
        f"AvgSimilarity={avg_similarity:.4f}, "
        f"Liveness={liveness_score:.2f}"
    )

    return {
        "status": status,
        "avg_similarity": round(avg_similarity, 4),
        "liveness_score": round(liveness_score, 2)
    }
