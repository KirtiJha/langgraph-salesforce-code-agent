#!/bin/bash

# Set environment variables if needed
export FRONTEND_PORT=3000

# Start the FastAPI application with proper worker configuration
uvicorn api.main:app \
    --host 0.0.0.0 \
    --port 8000 \
    --workers 1 \
    --log-level info \
    --proxy-headers \
    --forwarded-allow-ips "*" \