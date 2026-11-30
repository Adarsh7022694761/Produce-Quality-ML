from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

try:
    from src.quality_classifier import predict_produce_quality
except ImportError:
    from quality_classifier import predict_produce_quality

app = FastAPI(title="AgriConnect Produce Quality ML API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def health():
    return {"service": "Produce Quality Grading ML", "status": "ready"}


@app.post("/predict-quality")
async def classify_image(
    file: UploadFile = File(...),
    produce_type: str = Form("crop"),
):
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty image uploaded.")
    try:
        return predict_produce_quality(raw, produce_type)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))