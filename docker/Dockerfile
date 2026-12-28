# Small Linux with Python
FROM python:3.12-slim
WORKDIR /app

# Install the libraries first, so Docker can reuse this step
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the API and the exported model
COPY api/app.py api/app.py
COPY api/model/ api/model/

# Load the model from the folder, not from MLflow
ENV MODEL_URI=api/model
# Show Python messages in the logs immediately
ENV PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]