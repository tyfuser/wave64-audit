FROM python:3.12-slim

WORKDIR /opt/wave64-audit

COPY pyproject.toml LICENSE README.md ./
COPY src/ ./src/

RUN pip install --no-cache-dir --no-deps .

WORKDIR /workspace
ENTRYPOINT ["wave64-audit"]
CMD ["."]
