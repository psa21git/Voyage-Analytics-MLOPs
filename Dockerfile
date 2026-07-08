# Use a lightweight Python runtime as a parent image
FROM python:3.11-slim

# Set the working directory inside the container
WORKDIR /app

# Copy requirements file
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application directories into the container
COPY src/ /app/src/
COPY datasets/ /app/datasets/
COPY models/ /app/models/
COPY data/ /app/data/

# Expose port 5000 for Flask serving
EXPOSE 5000

# Set the PYTHONPATH so Python can locate our internal modules
ENV PYTHONPATH=/app/src

# Command to run the Flask app on startup
CMD ["python", "src/api/app.py"]
