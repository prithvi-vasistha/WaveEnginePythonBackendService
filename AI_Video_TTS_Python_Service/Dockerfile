# ─────────────────────────────────────────────
# Stage 1 – install Python dependencies
# ─────────────────────────────────────────────
FROM python:3.12-slim AS builder

WORKDIR /build

# System build deps (needed by some Python wheels)
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# CPU-only torch first (avoids downloading the ~2.5 GB CUDA bundle).
# All other packages come from PyPI.
COPY requirements.docker.txt .
RUN pip install --no-cache-dir --root-user-action=ignore --upgrade pip \
 && pip install --no-cache-dir --root-user-action=ignore \
        torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --root-user-action=ignore -r requirements.docker.txt


# ─────────────────────────────────────────────
# Stage 2 – lean runtime image
# ─────────────────────────────────────────────
FROM python:3.12-slim AS runtime

# espeak-ng is a runtime requirement of kokoro's G2P (misaki).
RUN apt-get update && apt-get install -y --no-install-recommends \
        espeak-ng \
    && rm -rf /var/lib/apt/lists/*

# Copy the installed site-packages from the builder — no build tools needed.
COPY --from=builder /usr/local/lib/python3.12/site-packages \
                    /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

WORKDIR /app
COPY . .

# HuggingFace model weights cache — mount a named volume here so weights are
# downloaded once and survive container restarts.
ENV HF_HOME=/cache/huggingface
ENV TRANSFORMERS_CACHE=/cache/huggingface
VOLUME ["/cache"]

EXPOSE 8000

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
