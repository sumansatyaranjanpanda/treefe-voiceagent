FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies needed for PyTorch, etc.
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy application code and install
COPY . .
RUN pip install --no-cache-dir . uvloop

# Create a non-root user
RUN useradd -m -s /bin/bash appuser
USER appuser

# Copy application code
COPY --chown=appuser:appuser . .

# Expose port
EXPOSE 8000

# Start Uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2", "--loop", "uvloop"]
