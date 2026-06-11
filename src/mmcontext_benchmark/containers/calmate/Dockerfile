# calmate — semantic cell-type label harmonisation (maps free-text labels to
# Cell Ontology terms). Kept as its own image because calmate[omicverse] pulls a
# stack that conflicts with SCSA's numpy<2 environment (the legacy setup used a
# separate calmate_venv for the same reason).
#
#   docker build -t mmcontext-bench/calmate:latest \
#     -f src/mmcontext_benchmark/containers/calmate/Dockerfile .
#
# then:
#   settings.container.images.calmate: mmcontext-bench/calmate:latest
FROM python:3.10-slim

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        git build-essential \
    && rm -rf /var/lib/apt/lists/*

# calmate + the omicverse backend used for ontology matching.
RUN pip install --no-cache-dir \
        "calmate[omicverse] @ git+https://github.com/mengerj/calmate.git" \
        pandas pyarrow

COPY src/mmcontext_benchmark/containers/calmate/entrypoint.py /opt/calmate/entrypoint.py

WORKDIR /work
ENTRYPOINT []
