FROM python:3.12-slim
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir uv==0.12.23 \
    && uv sync --frozen --no-dev --no-install-project \
    && uv pip install --no-cache --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu \
    && uv pip install --no-cache --python .venv/bin/python "transformers>=4.46,<5"
ENV PATH="/app/.venv/bin:$PATH" ASSIGNMENT5_MODEL_DIR="/models/rl"
ARG DOWNLOAD_MODEL=1
RUN if [ "$DOWNLOAD_MODEL" = "1" ]; then python assignment5/download_model.py /models/rl; fi
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
