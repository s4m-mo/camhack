from io import BytesIO
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
CLIENT_DIR = PROJECT_DIR / "client"
SSL_CERTFILE = PROJECT_DIR / "server.crt"
SSL_KEYFILE = PROJECT_DIR / "server.key"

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
async def process_images(images: list[UploadFile] = File(...)):
    if not images:
        raise HTTPException(status_code=400, detail="At least one image is required")

    loaded = []

    for image in images:
        content = await image.read()
        try:
            with Image.open(BytesIO(content)) as opened:
                converted = opened.convert("RGB")
                loaded.append(
                    (
                        np.array(converted, dtype=np.float32),
                        converted.width,
                        converted.height,
                    )
                )
        except UnidentifiedImageError:
            raise HTTPException(
                status_code=400, detail=f"Invalid image: {image.filename}"
            ) from None

    width = max(image_width for _, image_width, _ in loaded)
    height = max(image_height for _, _, image_height in loaded)
    totals = np.zeros((height, width, 3), dtype=np.float32)
    counts = np.zeros((height, width), dtype=np.float32)

    for pixels, image_width, image_height in loaded:
        x = width - image_width
        totals[:image_height, x:] += pixels
        counts[:image_height, x:] += 1

    averaged = np.divide(
        totals,
        counts[:, :, None],
        out=np.zeros_like(totals),
        where=counts[:, :, None] != 0,
    ).round().astype(np.uint8)
    output = BytesIO()
    Image.fromarray(averaged).save(output, format="PNG")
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
