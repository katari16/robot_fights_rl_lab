FROM nvcr.io/nvidia/isaac-lab:2.3.2

ENV ACCEPT_EULA=Y PRIVACY_CONSENT=Y OMNI_ENV_PRIVACY_CONSENT=Y
RUN printf '#!/bin/bash\nexec /isaac-sim/python.sh "$@"\n' > /usr/local/bin/python && \
    chmod +x /usr/local/bin/python && ln -sf /usr/local/bin/python /usr/local/bin/python3
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential rdma-core infiniband-diags ibverbs-utils perftest \
    libnccl2 libnccl-dev wget unzip && rm -rf /var/lib/apt/lists/*
# Preserve the tested headless startup workaround for A100/A800 GPUs.
RUN test -f /isaac-sim/kit/kit-gcov && \
    cp /isaac-sim/kit/kit-gcov /isaac-sim/kit/kit && \
    find /isaac-sim/extscache -name 'librtx.scenedb.plugin.so' -delete
# Cache the URDF importer before starting distributed jobs on restricted networks.
RUN mkdir -p /isaac-sim/extscache/isaacsim.asset.importer.urdf-2.4.31+107.3.3 && \
    wget -q 'https://d4i3qtqj3r0z5.cloudfront.net/isaacsim.asset.importer.urdf-2.4.31%2B107.3.3.lx64.r.cp311.zip' \
      -O /tmp/urdf_importer.zip && \
    unzip -qo /tmp/urdf_importer.zip -d /isaac-sim/extscache/isaacsim.asset.importer.urdf-2.4.31+107.3.3 && \
    rm /tmp/urdf_importer.zip
# Set PIP_INDEX_URL at build time if your cluster needs a package mirror.
ARG PIP_INDEX_URL=https://pypi.org/simple
# Open3D loads libusb when constructing robot collision meshes.
RUN apt-get update && apt-get install -y --no-install-recommends libusb-1.0-0 && \
    rm -rf /var/lib/apt/lists/*
WORKDIR /workspace/giga-brain-wbc
# Dependency layer: only pyproject.toml is copied before installing, so editing
# source code no longer invalidates (and re-downloads) the whole dependency set.
# Written without BuildKit-only syntax so the legacy builder also benefits.
COPY pyproject.toml ./
RUN python -c "import tomllib; d = tomllib.load(open('pyproject.toml', 'rb')); extra = d['project']['optional-dependencies']; print('\n'.join(d['project']['dependencies'] + extra['training'] + extra['download']))" > /tmp/requirements-train.txt \
    && cat /tmp/requirements-train.txt
RUN python -m pip install --no-cache-dir --index-url "$PIP_INDEX_URL" \
    -r /tmp/requirements-train.txt
# Validate the lazy import path used by the training entry point while building.
# This catches a NumPy/PyArrow mismatch before the image is pushed or scheduled.
# Kept before `COPY . .` so it stays cached across source edits.
RUN python -c "import numpy, pyarrow, datasets; from trl import ModelConfig, PPOConfig, ScriptArguments; print('Training imports OK:', 'numpy', numpy.__version__, 'pyarrow', pyarrow.__version__, 'datasets', datasets.__version__)"

# Source layer: changes on every code edit, but leaves the dependency layer
# above untouched.  --no-deps keeps this step to a few seconds.
COPY . .
RUN python -m pip install --no-cache-dir --no-deps --index-url "$PIP_INDEX_URL" "."
ENTRYPOINT []
CMD ["tail", "-f", "/dev/null"]
