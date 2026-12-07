FROM python:3.12-slim
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir uv==0.12.23 \
    && uv sync --frozen --no-dev --no-install-project \
    && uv pip install --python .venv/bin/python -r assignment5/requirements-training.txt
ENV PATH="/app/.venv/bin:$PATH" ASSIGNMENT5_MODEL_DIR="/models/rl"
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
