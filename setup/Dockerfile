# CPU image that runs every Part I lab. For GPU work, swap the base for an
# official PyTorch CUDA image and drop the CPU index URL.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv
WORKDIR /book
COPY . .
RUN uv pip install --system --index-url https://download.pytorch.org/whl/cpu torch && uv pip install --system -e .
ENV PYTHONPATH=/book HF_HOME=/book/.hf
CMD ["bash", "run_all.sh"]
