from pydantic import BaseModel

class FaceRegisterRequest(BaseModel):
    matric_number: str
    image: str

class FaceVerifyRequest(BaseModel):
    matric_number: str
    image: str
