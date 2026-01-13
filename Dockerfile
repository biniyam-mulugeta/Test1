FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY pyproject.toml .
# We use pip to install from pyproject.toml
RUN pip install --no-cache-dir .

# Copy source code
COPY src/ src/
COPY configs/ configs/

# Create directories
RUN mkdir -p outputs hospital_inbox hospital_outbox

# EXPOSE port
EXPOSE 8000

# Default command: Run API
CMD ["uvicorn", "src.deploy.api:app", "--host", "0.0.0.0", "--port", "8000"]
