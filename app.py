from fastapi import FastAPI, UploadFile, File
import shutil

from pipeline import run_pipeline

app = FastAPI()


@app.post("/ocr")
async def ocr(file: UploadFile = File(...)):

    print("Received OCR request")

    path = "/tmp/upload.jpg"

    with open(path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    text = run_pipeline(path)

    print("OCR completed")

    return {"text": text}