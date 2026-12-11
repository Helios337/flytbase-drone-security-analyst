# CPU-only runtime image. Containerised inference uses the CPU device; the
# macOS MPS path in config is for local runs, not for this image.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# ffmpeg/ffprobe decode the original video; libgl is needed by OpenCV.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml ./
COPY app ./app
# CPU wheels keep the image usable without a GPU runtime.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install .

COPY dashboard ./dashboard
COPY migrations ./migrations
COPY alembic.ini ./

EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
