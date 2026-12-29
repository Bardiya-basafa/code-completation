# CPU-only serving image (ONNX Runtime, no torch).
# Build from the repo root:  docker build -f service/Dockerfile -t tinycode .
# Run:  docker run -p 8000:8000 -v $PWD/export:/models -e TINYCODE_MODEL=/models/onnx \
#           -e TINYCODE_TOKENIZER=/models/tokenizer.json tinycode
FROM python:3.11-slim

WORKDIR /app
COPY service/requirements.txt /app/service/requirements.txt
RUN pip install --no-cache-dir -r /app/service/requirements.txt

COPY src/__init__.py src/generation.py src/inference.py src/onnx_backend.py src/tokenizer.py /app/src/
COPY service /app/service

ENV TINYCODE_BACKEND=onnx TINYCODE_DEVICE=cpu TINYCODE_THREADS=4
EXPOSE 8000
CMD ["uvicorn", "service.app:app", "--host", "0.0.0.0", "--port", "8000"]
