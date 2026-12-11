FROM python:3.12-alpine

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# The runner starts as UID/GID 65534 with a read-only root filesystem.
WORKDIR /sandbox
USER 65534:65534
