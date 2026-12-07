"""Step 4a: one-process, thread-safe localhost cloud simulation."""

import argparse
from contextlib import asynccontextmanager
from typing import Annotated

from lab_common import ROOT, LiteModel

import numpy as np
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

Pixel = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]


class ImageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    data: list[Pixel] = Field(min_length=784, max_length=784)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = LiteModel(ROOT / "model.tflite")
    yield


app = FastAPI(title="Lab 1 - Cloud Inference Simulation", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, error: RequestValidationError) -> JSONResponse:
    # Do not echo raw pixels or non-JSON NaN/Infinity in validation responses.
    details = [{key: item[key] for key in ("loc", "msg", "type")} for item in error.errors()]
    return JSONResponse(status_code=422, content={"detail": details})


@app.get("/")
def health(request: Request) -> dict:
    return {"status": "healthy", "model_sha256": request.app.state.model.sha256}


@app.post("/infer")
def infer(body: ImageRequest, request: Request) -> dict:
    x = np.asarray(body.data, dtype=np.float32).reshape(1, 28, 28, 1)
    return {**request.app.state.model.predict(x), "raw_float32_bytes": x.nbytes}


if __name__ == "__main__":
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
