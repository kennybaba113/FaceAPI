# app/main.py
from fastapi import FastAPI
from app.routes import face
from app.services.face_service import generate_embeddings_from_folder

app = FastAPI(title="UNIOSUN Face API")

app.include_router(face.router)

# ---------------- AUTOMATIC EMBEDDINGS ----------------
@app.on_event("startup")
def startup_event():
    print("[INFO] Scanning student images for missing embeddings...")
    generate_embeddings_from_folder()
    print("[INFO] Embedding generation completed.")
