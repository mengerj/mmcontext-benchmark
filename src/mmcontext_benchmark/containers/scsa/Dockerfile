# SCSA marker-gene cell-type annotator + benchmark entrypoint.
#
# SCSA needs numpy<2.0 (it uses numpy.asfarray), which is why it gets its own
# image instead of sharing the benchmark environment. Build from the repo root:
#
#   docker build -t mmcontext-bench/scsa:latest \
#     -f src/mmcontext_benchmark/containers/scsa/Dockerfile .
#
# then point the benchmark config at it:
#   settings.container.images.scsa: mmcontext-bench/scsa:latest
FROM python:3.10-slim

ENV DEBIAN_FRONTEND=noninteractive \
    SCSA_DIR=/opt/SCSA \
    SCSA_DB=/opt/SCSA/whole_v2.db

RUN apt-get update && apt-get install -y --no-install-recommends \
        git build-essential \
    && rm -rf /var/lib/apt/lists/*

# SCSA itself (includes the marker database whole_v2.db).
RUN git clone --depth 1 https://github.com/bioinfo-ibms-pumc/SCSA.git /opt/SCSA

# SCSA runtime + clustering/marker-detection deps for the entrypoint.
RUN pip install --no-cache-dir \
        "numpy<2.0" "pandas<2.0" scipy louvain scanpy anndata pyarrow

# Benchmark entrypoint (self-contained; no mmcontext import needed inside).
COPY src/mmcontext_benchmark/containers/scsa/entrypoint.py /opt/scsa/entrypoint.py

WORKDIR /work
ENTRYPOINT []
