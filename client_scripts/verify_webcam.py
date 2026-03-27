import cv2
import base64
import requests
import json
import uuid
import time

# -------------------- CONFIG --------------------
API_URL = "http://127.0.0.1:8000/face/verify_live"
  # FastAPI endpoint
CAMERA_INDEX = 0  # default webcam
NUM_FRAMES = 3   # number of frames to capture for multi-frame verification
DELAY_BETWEEN_FRAMES = 1.0  # seconds between frames

# -------------------- FUNCTIONS --------------------
def capture_frames(num_frames=3):
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return []

    print(f"Capturing {num_frames} frames. Please look at the camera and smile...")

    frames = []
    for i in range(num_frames):
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to capture frame.")
                break

            display_frame = frame.copy()
            cv2.putText(display_frame, f"Frame {i+1}/{num_frames}", (10,30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
            cv2.imshow("Face Verification", display_frame)
            key = cv2.waitKey(1)

            # Capture automatically after short delay
            time.sleep(DELAY_BETWEEN_FRAMES)

            # Save captured frame
            frame_path = f"temp_capture_{uuid.uuid4().hex}.jpg"
            cv2.imwrite(frame_path, frame)
            print(f"[INFO] Captured frame {i+1} → {frame_path}")
            frames.append(frame_path)
            break

    cap.release()
    cv2.destroyAllWindows()
    return frames

# Convert image to base64
def encode_image_base64(img_path):
    with open(img_path, "rb") as f:
        encoded = base64.b64encode(f.read()).decode("utf-8")
    return encoded

# Send image + matric number to FastAPI
def verify_face(matric_number, img_b64):
    payload = {
        "matric_number": matric_number,
        "image": img_b64
    }
    try:
        response = requests.post(API_URL, json=payload, timeout=30)
        return response.json()
    except Exception as e:
        return {"error": str(e)}

# -------------------- MAIN --------------------
if __name__ == "__main__":
    print("===== Student Face Verification =====")
    matric_number = input("Enter your matric number (e.g., 2023/49155): ").strip()

    frames = capture_frames(NUM_FRAMES)
    if not frames:
        print("No frames captured. Exiting...")
        exit()

    # Send each frame to API and collect results
    results = []
    for frame_path in frames:
        img_b64 = encode_image_base64(frame_path)
        result = verify_face(matric_number, img_b64)
        results.append(result)

    # Aggregate results
    match_count = sum(1 for r in results if r.get("status") == "MATCH")
    avg_similarity = sum(r.get("similarity",0) for r in results) / len(results)
    liveness_scores = [r.get("liveness_score", 0) for r in results]
    avg_liveness = sum(liveness_scores) / len(results) if liveness_scores else 0

    final_status = "MATCH" if match_count >= (NUM_FRAMES // 2 + 1) else "NO_MATCH"

    print("\n===== Verification Summary =====")
    print(f"Frames captured: {len(frames)}")
    print(f"Frames matched: {match_count}")
    print(f"Average similarity: {avg_similarity:.4f}")
    print(f"Average liveness score: {avg_liveness:.2f}")
    print(f"Final status: {final_status}")
    print("\nDetailed frame results:")
    print(json.dumps(results, indent=4))
