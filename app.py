from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import numpy as np
from model_def import TimeSeriesTransformer

app = FastAPI(
    title="Crypto Forecast API",
    description="Transformer-based short-term return forecasting",
    version="1.0.0",
)

# -----------------------------
# Model + device setup
# -----------------------------
DEVICE = torch.device("cpu")

try:
    # MUST MATCH TRAINING EXACTLY
    model = TimeSeriesTransformer(
        input_dim=6,
        d_model=256,
        nhead=8,
        num_layers=6,
        dim_feedforward=512,
        output_dim=3,
        dropout=0.1,
        seq_len=400,
    )

    print("Loading model.pth...")
    state_dict = torch.load("model.pth", map_location=DEVICE)

    print("State dict keys:", len(state_dict.keys()))
    model.load_state_dict(state_dict, strict=True)

    model.to(DEVICE)
    model.eval()

    print("Model loaded successfully.")

except Exception as e:
    raise RuntimeError(f"Model failed to load: {e}")


# -----------------------------
# Request/Response Schemas
# -----------------------------
class ForecastRequest(BaseModel):
    past_features: list[list[float]]


class ForecastResponse(BaseModel):
    return_30m: float
    return_1h: float
    return_4h: float


# -----------------------------
# Health Check
# -----------------------------
@app.get("/", tags=["health"])
async def health():
    return {"status": "ok"}


# -----------------------------
# Forecast Endpoint
# -----------------------------
@app.post("/forecast", response_model=ForecastResponse, tags=["forecast"])
async def forecast(req: ForecastRequest):
    try:
        x = torch.tensor(req.past_features, dtype=torch.float32).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            preds = model(x)[0].cpu().tolist()

        return ForecastResponse(
            return_30m=float(preds[0]),
            return_1h=float(preds[1]),
            return_4h=float(preds[2]),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model inference failed: {e}")