# CPU-only runtime image. Containerised inference uses the CPU device; the
# macOS MPS path in config is for local runs, not for this image.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# ffmpeg/ffprobe decode the original video; libgl is needed by OpenCV.
# Debian sources use http by default; this host blocks plain HTTP, so rewrite
# them to https before refreshing the package index.
RUN sed -i 's|http://deb.debian.org|https://deb.debian.org|g; s|http://security.debian.org|https://security.debian.org|g' \
        /etc/apt/sources.list.d/debian.sources \
    && apt-get update \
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
COPY scripts ./scripts
COPY seeds ./seeds

# The recorded clip is 659 MB, larger than Railway's smallest volume. Bake the
# immutable dataset and weights into the image; the volume holds evidence only.
RUN python scripts/bake_assets.py /opt/assets

EXPOSE 8000 8501
CMD ["bash", "scripts/start.sh"]
