# SynapShard Dockerfile
# Build:  docker build -t synapshard .
# Test:   docker run -it synapshard python -m pytest tests/ -v

FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential wget git \
    && rm -rf /var/lib/apt/lists/*

ARG GO_VERSION=1.22.0
RUN wget -q https://go.dev/dl/go${GO_VERSION}.linux-amd64.tar.gz \
    && tar -C /usr/local -xzf go${GO_VERSION}.linux-amd64.tar.gz \
    && rm go${GO_VERSION}.linux-amd64.tar.gz
ENV PATH="/usr/local/go/bin:${PATH}"

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

RUN cd simulation/block-emulator && go build -o blockEmulator . || true

CMD ["python", "-m", "pytest", "tests/", "-v"]
