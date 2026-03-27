import base64
import tempfile
import os

def save_base64_image(base64_str):
    base64_str = base64_str.split(",")[-1]
    img_bytes = base64.b64decode(base64_str)

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".jpg")
    tmp.write(img_bytes)
    tmp.close()

    return tmp.name
