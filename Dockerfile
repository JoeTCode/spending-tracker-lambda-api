# Base image with Python 3.11
# FROM python:3.11-slim
FROM public.ecr.aws/lambda/python:3.13

# Set working directory
# WORKDIR /app

# Copy requirements
# COPY requirements.txt .
COPY requirements.txt ${LAMBDA_TASK_ROOT}

# Install dependencies
# RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir -r ${LAMBDA_TASK_ROOT}/requirements.txt

# Copy application code
# COPY app.py .
COPY app.py ${LAMBDA_TASK_ROOT}

# COPY saved_models ./saved_models
# COPY data ./data
COPY data ${LAMBDA_TASK_ROOT}/data

# Expose port
# EXPOSE 8000

# Command to run server
# CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
# Set Lambda handler
CMD ["app.handler"]