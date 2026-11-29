import logging
from io import BytesIO
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from processors import PROCESSORS

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
CLIENT_DIR = PROJECT_DIR / "client"
SSL_CERTFILE = PROJECT_DIR / "server.crt"
SSL_KEYFILE = PROJECT_DIR / "server.key"
LOGGER = logging.getLogger(__name__)

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/processImages")
async def process_images(
    images: list[UploadFile],
    op: str
):
    LOGGER.debug("Processing started")
    if not images:
        raise HTTPException(status_code=400, detail="At least one image is required")

    loaded = []

    for image in images:
        content = await image.read()
        try:
            with Image.open(BytesIO(content)) as opened:
                loaded.append(opened.convert("RGB"))
        except UnidentifiedImageError:
            raise HTTPException(
                status_code=400, detail=f"Invalid image: {image.filename}"
            ) from None

    processor = PROCESSORS.get(op)

    output = BytesIO()
    processor(loaded).save(output, format="PNG", compress_level=9)
    return Response(content=output.getvalue(), media_type="image/png")


# Serve the static client. Mounted last so API routes above take precedence.
app.mount("/", StaticFiles(directory=CLIENT_DIR, html=True), name="client")


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        ssl_certfile=str(SSL_CERTFILE),
        ssl_keyfile=str(SSL_KEYFILE),
    )
