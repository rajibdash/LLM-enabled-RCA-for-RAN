# syntax=docker/dockerfile:1
#
# Two images can be built from this file:
#   docker build -t ran-rca .                            the installed command (default)
#   docker build -t ran-rca-project --target project .   the full project with tests

ARG PYTHON_VERSION=3.12

FROM python:${PYTHON_VERSION}-slim AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore
RUN useradd --create-home --uid 10001 app

# Build the wheel.
FROM base AS builder
WORKDIR /build
RUN pip install --no-cache-dir build
COPY pyproject.toml MANIFEST.in README.md LICENSE ./
COPY src ./src
RUN python -m build --wheel --outdir /dist

# Full project: source, tests, docs, scripts and notebook.
FROM base AS project
WORKDIR /app
COPY --chown=app:app . .
RUN pip install --no-cache-dir -e ".[dev]"
USER app
CMD ["python", "-m", "pytest", "-p", "no:cacheprovider"]

# Installed package only. Kept last so that it is the default target.
FROM base AS package
COPY --from=builder /dist /tmp/dist
RUN pip install --no-cache-dir /tmp/dist/*.whl && rm -rf /tmp/dist
COPY tests/fixtures/sample_incident.json /opt/ran-rca/sample_incident.json
WORKDIR /data
USER app
ENTRYPOINT ["rca-pipeline"]
CMD ["/opt/ran-rca/sample_incident.json", "--incident-id", "docker-demo"]
