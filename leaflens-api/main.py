"""
LeafLens API — FastAPI server
Endpoints:
  POST /predict   → full inference (cls + seg + severity + heatmaps)
  GET  /health    → liveness probe
  GET  /classes   → list of 38 plant disease classes
"""
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
from dotenv import load_dotenv
load_dotenv(".env.local")
load_dotenv() 
import os
if os.environ.get("GEMINI_API_KEY"):
    print("[LeafLens] Environment loaded.")
else:
    print("[LeafLens] warning")

from inference import run_inference, PLANT_CLASSES, get_session

app = FastAPI(
    title="LeafLens API",
    description="Plant disease detection API backed by a multi-task CNN-Transformer hybrid model (ONNX).",
    version="1.0.0",
)

# ─── CORS ─────────────────────────────────────────────────────────────────────
# Allow frontend on localhost:3000 and any Vercel deployment
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "https://*.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Startup: pre-load model ───────────────────────────────────────────────────
@app.on_event("startup")
async def startup_event():
    print("[LeafLens] Pre-loading ONNX model...")
    get_session()
    print("[LeafLens] Ready.")


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "model": "hybrid_multitask.onnx"}


@app.get("/classes")
async def classes():
    return {"classes": PLANT_CLASSES, "count": len(PLANT_CLASSES)}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image (jpeg/png/webp).")

    # Read image bytes
    image_bytes = await file.read()
    if len(image_bytes) > 20 * 1024 * 1024:  # 20 MB limit
        raise HTTPException(status_code=413, detail="Image too large. Max 20 MB.")

    try:
        result = run_inference(image_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(e)}")

    return JSONResponse(content=result)


# ─── Dev entrypoint ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
