# The base tag floats within 3.13 on purpose: a rebuild picks up operating-system security fixes.
FROM python:3.13-slim AS build
RUN pip install --no-cache-dir uv==0.14.0
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_CACHE=1 VIRTUAL_ENV=/opt/venv
WORKDIR /src
RUN uv venv /opt/venv
# Dependencies first: this slow layer is rebuilt when the lock changes, not on every code edit.
COPY deploy/requirements.lock ./
RUN uv pip install --require-hashes -r requirements.lock
COPY pyproject.toml README.md ./
COPY src ./src
RUN uv pip install --no-deps .

# Its own stage, so the 87 MB model is downloaded once and not again after each code edit.
FROM python:3.13-slim AS model
WORKDIR /app
COPY scripts/download_model.py ./
RUN python download_model.py

FROM python:3.13-slim
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    # The official ONNX Runtime wheel reports usage to Microsoft unless told not to.
    ORT_DISABLE_TELEMETRY=1 \
    # Nothing here queries the extra "_created" series of every counter and histogram.
    PROMETHEUS_DISABLE_CREATED_SERIES=true
RUN pip uninstall --yes --root-user-action=ignore pip \
    && useradd --uid 10001 --no-create-home llmgate
WORKDIR /app
COPY --from=build /opt/venv /opt/venv
# Baked in rather than on a volume: the router was trained on this exact embedding model, so the
# two must ship and roll back together, and a new replica must not depend on a download to start.
COPY --from=model /app/models ./models
COPY artifacts/router ./artifacts/router
COPY config/demo.yaml ./config/demo.yaml
# Numeric, so Kubernetes can check runAsNonRoot without reading /etc/passwd.
USER 10001
EXPOSE 8000
# Liveness only. Readiness depends on upstreams, and restarting this container cannot fix those.
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/healthz', timeout=2)"]
# One worker per container: metrics, breakers and the memory cache live in the process. Scale by
# adding containers.
ENTRYPOINT ["python", "-m", "llmgate", "--host", "0.0.0.0"]
CMD ["--config", "config/demo.yaml"]
