from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from spam import predict

app = FastAPI()
INDEX_PATH = Path(__file__).parent / "index.html"


class SMS(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    message: str = Field(min_length=1, max_length=1000)


@app.get("/")
def home():
    return FileResponse(INDEX_PATH)


@app.post("/predict")
def classify(sms: SMS):
    results = predict([sms.message])
    return results[0]