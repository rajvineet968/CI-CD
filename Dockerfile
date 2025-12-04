
FROM python:3.10-slim

WORKDIR /app

# Install system deps (optional, keep minimal)
RUN pip install --upgrade pip

# Copy requirements and install
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy app code and models
COPY . .

EXPOSE 8000

# Start FastAPI app (from Step 5)
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
