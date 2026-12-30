# syntax=docker/dockerfile:1
# One image: Python 3.11, the locked dependencies (torch with CUDA 12.6) and surgepy, Surge XT's
# Python bindings, built from source. The NVIDIA Container Toolkit provides the GPU driver.

ARG UBUNTU_IMAGE=ubuntu:24.04@sha256:68ee22004a9109b44973313b02ff7b1de250f1de0f5ecb628d73f579aaff33ac
ARG UV_IMAGE=ghcr.io/astral-sh/uv:0.13.1@sha256:4a1f3666816dafadd20ceb71eac9a7d56d7ef30279f7d64048519ab901ada336

FROM ${UV_IMAGE} AS uv

FROM ${UBUNTU_IMAGE} AS base
ARG UID=1000
ARG GID=1000
ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_CACHE_DIR=/opt/uv-cache \
    UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH
RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates git libsndfile1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=uv /uv /uvx /usr/local/bin/
COPY .python-version /tmp/.python-version
RUN uv python install --no-cache "$(cat /tmp/.python-version)" && rm /tmp/.python-version
ENV UV_PYTHON_DOWNLOADS=never
# ubuntu:24.04 has a user at 1000:1000; replace it with "zk" at the host's UID/GID.
RUN userdel --remove ubuntu 2>/dev/null || true \
    && groupadd --gid "${GID}" zk \
    && useradd --uid "${UID}" --gid "${GID}" --create-home --shell /bin/bash zk \
    && mkdir -p /workspace /opt/venv /opt/uv-cache \
    && chown zk:zk /workspace /opt/venv /opt/uv-cache
USER zk
WORKDIR /workspace

# Surge XT 1.3.4 from source, only the surgepy target.
FROM base AS surge-build
ARG SURGE_TAG=release_xt_1.3.4
ARG SURGE_COMMIT=f7b97c682ade0b87da85ca5968b63d5c7c98e68d
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build pkg-config \
        libcairo-dev libxkbcommon-x11-dev libxkbcommon-dev libxcb-cursor-dev libxcb-keysyms1-dev \
        libxcb-util-dev libxrandr-dev libxinerama-dev libxcursor-dev libasound2-dev \
        libjack-jackd2-dev libfreetype-dev libfontconfig1-dev \
    && rm -rf /var/lib/apt/lists/*
RUN git clone --depth 1 --branch "${SURGE_TAG}" --recurse-submodules --shallow-submodules \
        https://github.com/surge-synthesizer/surge.git /src/surge \
    && test "$(git -C /src/surge rev-parse HEAD)" = "${SURGE_COMMIT}"
RUN PY="$(uv python find --no-project 3.11)" \
    && cmake -S /src/surge -B /src/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DSURGE_BUILD_PYTHON_BINDINGS=ON -DPython_EXECUTABLE="$PY" -DPYTHON_EXECUTABLE="$PY" \
    && cmake --build /src/build --target surgepy

FROM base AS zk
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends libasound2t64 libfreetype6 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=surge-build /src/surge/resources/data /usr/share/surge-xt
COPY --from=surge-build /src/build/src/surge-python/surgepy.cpython-311-x86_64-linux-gnu.so /opt/surge/python/
USER zk
ENV PYTHONPATH=/opt/surge/python \
    HF_HOME=/workspace/cache/huggingface \
    TORCH_HOME=/workspace/cache/torch \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    NUMBA_CACHE_DIR=/tmp/numba \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility
ARG UID=1000
ARG GID=1000
COPY --chown=zk:zk pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/opt/uv-cache,uid=${UID},gid=${GID} \
    uv sync --locked --no-install-project
COPY --chown=zk:zk . .
RUN --mount=type=cache,target=/opt/uv-cache,uid=${UID},gid=${GID} \
    uv sync --locked
CMD ["bash"]
