"""AeroGuard REST API.

Run: uvicorn api.main:app --port 8000   (interactive docs at http://127.0.0.1:8000/docs)
Models are read from $AEROGUARD_MODELS_DIR (default: the models shipped in the package).
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field, create_model

from aeroguard import __version__
from aeroguard.config import DEPLOYED_MODELS_DIR
from aeroguard.data.loader import COLUMNS
from aeroguard.inference import (
    DISCLAIMER,
    AeroGuardService,
    InvalidInputError,
    read_observations,
)

MAX_UPLOAD_BYTES = 20_000_000

Observation = create_model(
    "Observation",
    unit_id=(int, Field(ge=1)),
    cycle=(int, Field(ge=1)),
    **{name: (float, ...) for name in COLUMNS[2:]},
)


class PredictRequest(BaseModel):
    observations: list[Observation] = Field(min_length=1)  # type: ignore[valid-type]
    regime: Literal["auto", "single_condition", "multi_condition"] = "auto"


class EnginePrediction(BaseModel):
    unit_id: int
    cycle: int
    predicted_rul: float
    lower: float
    upper: float
    regime: str
    early_life: bool = Field(
        description="Prediction in the early-life range: the true RUL may be much longer."
    )
    warning: str


class PredictResponse(BaseModel):
    predictions: list[EnginePrediction]
    disclaimer: str = DISCLAIMER


@lru_cache(maxsize=1)
def get_service() -> AeroGuardService:
    return AeroGuardService.from_directory(
        Path(os.environ.get("AEROGUARD_MODELS_DIR", DEPLOYED_MODELS_DIR))
    )


Service = Annotated[AeroGuardService, Depends(get_service)]
Regime = Literal["auto", "single_condition", "multi_condition"]

app = FastAPI(title="AeroGuard ML", version=__version__, description=DISCLAIMER)


def run(service: AeroGuardService, frame: pd.DataFrame, regime: str) -> PredictResponse:
    try:
        result = service.predict(frame, regime)
    except InvalidInputError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return PredictResponse(predictions=result.to_dict(orient="records"))


@app.get("/health")
def health(service: Service) -> dict:
    return {"status": "ok", "models": sorted(service.predictors), "version": __version__}


@app.get("/models")
def models(service: Service) -> dict:
    return {"disclaimer": DISCLAIMER, "models": service.metadata()}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest, service: Service):
    frame = pd.DataFrame([o.model_dump() for o in request.observations])
    return run(service, frame, request.regime)


@app.post("/predict/file", response_model=PredictResponse)
async def predict_file(
    file: Annotated[UploadFile, File()],
    service: Service,
    regime: Regime = "auto",
):
    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="file larger than 20 MB")
    try:
        frame = read_observations(content, file.filename or "")
    except (InvalidInputError, UnicodeDecodeError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return run(service, frame, regime)
