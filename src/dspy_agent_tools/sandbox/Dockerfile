ARG PYTHON_VERSION=3.13
FROM mirror.gcr.io/library/python:${PYTHON_VERSION}-slim

ARG GUEST_SYSTEM_PACKAGES="bash ca-certificates coreutils curl fd-find findutils grep ripgrep"
ARG GUEST_REQUIREMENTS=""

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        $GUEST_SYSTEM_PACKAGES \
    && rm -rf /var/lib/apt/lists/*

RUN if [ -n "$GUEST_REQUIREMENTS" ]; then \
        python -m pip install --no-cache-dir $GUEST_REQUIREMENTS; \
    fi

WORKDIR /workspace
