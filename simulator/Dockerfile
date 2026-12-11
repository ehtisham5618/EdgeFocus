# EdgeFocus device image. Built for linux/arm64 (the Raspberry Pi OS 64-bit
# architecture, run under QEMU emulation for compatibility checks) and for
# linux/amd64 (run natively with a Raspberry Pi 4 resource envelope for timing).
# Base: Debian 12 "bookworm", the same Debian release Raspberry Pi OS is built on.
FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    TF_CPP_MIN_LOG_LEVEL=2 GLOG_minloglevel=2

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libegl1 libgles2 iproute2 iputils-ping \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-edge.txt .
# Edge stack only: MediaPipe, LiteRT (TFLite runtime), OpenCV, Flask. No TensorFlow.
RUN pip install -r requirements-edge.txt

COPY edgefocus ./edgefocus
COPY configs ./configs
COPY models ./models
COPY benchmark ./benchmark
COPY simulator/netem.sh /usr/local/bin/netem
RUN chmod +x /usr/local/bin/netem

ENV EDGEFOCUS_DEVICE="Raspberry Pi 4B (simulated)"
EXPOSE 5000 8000
CMD ["python", "-m", "edgefocus.edge_node", "--source", "bridge", "--port", "5000"]
