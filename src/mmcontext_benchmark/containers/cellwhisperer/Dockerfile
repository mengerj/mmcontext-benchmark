# CellWhisperer joint text/omics model + benchmark entrypoint.
#
# CellWhisperer pins torch==2.2.0, transformers==4.34.1, lightning==2.1.0 and
# numpy<2.0 and vendors Geneformer — a stack that conflicts with the benchmark
# environment, hence its own image. Build from the repo root:
#
#   docker build -t mmcontext-bench/cellwhisperer:latest \
#     -f src/mmcontext_benchmark/containers/cellwhisperer/Dockerfile .
#
# then point the benchmark config at it:
#   settings.container.images.cellwhisperer: mmcontext-bench/cellwhisperer:latest
#
# The joint-embedding checkpoint is large and license-bound; mount or COPY it in
# and set CW_CHECKPOINT accordingly.
FROM python:3.10-slim

ENV DEBIAN_FRONTEND=noninteractive \
    CW_CHECKPOINT=/opt/cellwhisperer/cellwhisperer_jointemb_v1.ckpt

RUN apt-get update && apt-get install -y --no-install-recommends \
        git git-lfs build-essential \
    && git lfs install \
    && rm -rf /var/lib/apt/lists/*

# Clone CellWhisperer (+ vendored Geneformer submodule with LFS weights).
RUN git clone --recurse-submodules https://github.com/mengerj/CellWhisperer.git /opt/cellwhisperer/CellWhisperer \
    && cd /opt/cellwhisperer/CellWhisperer/modules/Geneformer \
    && (git lfs pull || true)

RUN pip install --no-cache-dir \
        "numpy<2.0" anndata==0.10.2 transformers==4.34.1 torch==2.2.0 lightning==2.1.0 \
        datasets==2.12.0 seaborn scikit-learn scanpy wandb zarr scib pybiomart pyarrow \
    && pip install --no-cache-dir -e /opt/cellwhisperer/CellWhisperer \
    && pip install --no-cache-dir -e /opt/cellwhisperer/CellWhisperer/modules/Geneformer

# Benchmark entrypoint.
COPY src/mmcontext_benchmark/containers/cellwhisperer/entrypoint.py /opt/cellwhisperer/entrypoint.py

WORKDIR /work
ENTRYPOINT []
