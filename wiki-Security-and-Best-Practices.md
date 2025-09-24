# Security and Best Practices

## Overview

This guide covers security configurations, deployment best practices, and production optimization for the ISC-CodeConnect agent system.

## Table of Contents

- [Security Configuration](#security-configuration)
- [Authentication & Authorization](#authentication--authorization)
- [Environment Security](#environment-security)
- [API Security](#api-security)
- [Vector Database Security](#vector-database-security)
- [Production Deployment](#production-deployment)
- [Performance Optimization](#performance-optimization)
- [Monitoring & Alerting](#monitoring--alerting)
- [Code Security](#code-security)
- [Compliance](#compliance)

## Security Configuration

### Environment Variables Security

```bash
# Use secure environment variable management
export WATSONX_API_KEY="your-secure-api-key"
export MILVUS_URI="your-secure-milvus-endpoint"
export GITHUB_TOKEN="your-secure-github-token"

# Never commit these to version control
echo "*.env" >> .gitignore
echo ".env.local" >> .gitignore
```

### Secrets Management

- Use AWS Secrets Manager, Azure Key Vault, or similar
- Rotate API keys regularly (quarterly)
- Implement least-privilege access
- Use service accounts for production

### Configuration Security

```python
# settings.py - Secure configuration example
import os
from pathlib import Path

class SecurityConfig:
    # API Security
    API_KEY_ROTATION_DAYS = 90
    MAX_REQUEST_RATE = 100  # requests per minute
    REQUEST_TIMEOUT = 30

    # Encryption
    ENCRYPT_AT_REST = True
    TLS_VERSION = "1.2"

    # Validation
    INPUT_VALIDATION = True
    SANITIZE_OUTPUTS = True
```

## Authentication & Authorization

### API Authentication

```python
# JWT Token validation example
from fastapi import HTTPException, Depends
from fastapi.security import HTTPBearer

security = HTTPBearer()

async def verify_token(token: str = Depends(security)):
    try:
        # Validate JWT token
        payload = jwt.decode(token.credentials, SECRET_KEY, algorithms=["HS256"])
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Token expired")
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid token")
```

### Role-Based Access Control (RBAC)

```python
class UserRole(Enum):
    ADMIN = "admin"
    DEVELOPER = "developer"
    VIEWER = "viewer"

def require_role(required_role: UserRole):
    def decorator(func):
        async def wrapper(user=Depends(get_current_user)):
            if user.role != required_role:
                raise HTTPException(status_code=403, detail="Insufficient permissions")
            return await func(user)
        return wrapper
    return decorator

@app.post("/admin/agents")
@require_role(UserRole.ADMIN)
async def create_agent(user: User):
    # Admin-only endpoint
    pass
```

## Environment Security

### Development Environment

```bash
# Secure development setup
python -m venv venv
source venv/bin/activate
pip install --upgrade pip

# Install security tools
pip install safety bandit semgrep
pip install -r requirements.txt

# Run security checks
safety check
bandit -r src/
semgrep --config=auto src/
```

### Production Environment

```dockerfile
# Secure Docker configuration
FROM python:3.12-slim

# Create non-root user
RUN groupadd -r appuser && useradd -r -g appuser appuser

# Set secure permissions
COPY --chown=appuser:appuser . /app
WORKDIR /app
USER appuser

# Health check
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Secure startup
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

## API Security

### Rate Limiting

```python
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

@app.post("/generate")
@limiter.limit("10/minute")
async def generate_code(request: Request, payload: GenerationRequest):
    # Rate-limited endpoint
    return await agent_service.generate(payload)
```

### Input Validation & Sanitization

```python
from pydantic import BaseModel, validator
import re

class SecureGenerationRequest(BaseModel):
    prompt: str
    language: str

    @validator('prompt')
    def validate_prompt(cls, v):
        # Sanitize input
        if len(v) > 10000:
            raise ValueError("Prompt too long")

        # Remove potentially dangerous patterns
        dangerous_patterns = [
            r'eval\s*\(',
            r'exec\s*\(',
            r'__import__',
            r'subprocess',
        ]

        for pattern in dangerous_patterns:
            if re.search(pattern, v, re.IGNORECASE):
                raise ValueError("Potentially dangerous content detected")

        return v.strip()

    @validator('language')
    def validate_language(cls, v):
        allowed_languages = ['apex', 'javascript', 'java', 'python']
        if v.lower() not in allowed_languages:
            raise ValueError(f"Language must be one of: {allowed_languages}")
        return v.lower()
```

### CORS Configuration

```python
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://your-domain.com"],  # Specific origins only
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Authorization", "Content-Type"],
    expose_headers=["X-Request-ID"],
)
```

## Vector Database Security

### Milvus Security Configuration

```python
# Secure Milvus connection
from pymilvus import connections, utility

def secure_milvus_connection():
    connections.connect(
        alias="default",
        host=os.getenv("MILVUS_HOST"),
        port=os.getenv("MILVUS_PORT"),
        user=os.getenv("MILVUS_USER"),
        password=os.getenv("MILVUS_PASSWORD"),
        secure=True,  # Enable TLS
        timeout=30
    )

    # Verify connection health
    if not utility.get_connection().is_connected:
        raise ConnectionError("Failed to connect to Milvus")
```

### Data Encryption

```python
# Encrypt sensitive data before storage
from cryptography.fernet import Fernet

class DataEncryption:
    def __init__(self):
        self.key = os.getenv("ENCRYPTION_KEY").encode()
        self.cipher = Fernet(self.key)

    def encrypt_text(self, text: str) -> str:
        return self.cipher.encrypt(text.encode()).decode()

    def decrypt_text(self, encrypted_text: str) -> str:
        return self.cipher.decrypt(encrypted_text.encode()).decode()

# Usage in vector storage
def store_encrypted_embedding(text: str, metadata: dict):
    encryption = DataEncryption()

    # Encrypt sensitive metadata
    if 'source_code' in metadata:
        metadata['source_code'] = encryption.encrypt_text(metadata['source_code'])

    # Store in Milvus
    collection.insert([embedding, metadata])
```

## Production Deployment

### Container Security

```yaml
# docker-compose.prod.yml
version: "3.8"
services:
  app:
    image: isc-code-connect:latest
    restart: unless-stopped
    read_only: true
    tmpfs:
      - /tmp
      - /var/tmp
    security_opt:
      - no-new-privileges:true
    cap_drop:
      - ALL
    cap_add:
      - NET_BIND_SERVICE
    networks:
      - app-network
    environment:
      - NODE_ENV=production
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3

networks:
  app-network:
    driver: bridge
    internal: true
```

### Load Balancer Configuration

```nginx
# nginx.conf - Secure reverse proxy
upstream app_servers {
    server app1:8000;
    server app2:8000;
    server app3:8000;
}

server {
    listen 443 ssl http2;
    server_name your-domain.com;

    # SSL Configuration
    ssl_certificate /path/to/cert.pem;
    ssl_certificate_key /path/to/key.pem;
    ssl_protocols TLSv1.2 TLSv1.3;
    ssl_ciphers ECDHE-RSA-AES256-GCM-SHA512:DHE-RSA-AES256-GCM-SHA512;

    # Security headers
    add_header X-Frame-Options DENY;
    add_header X-Content-Type-Options nosniff;
    add_header X-XSS-Protection "1; mode=block";
    add_header Strict-Transport-Security "max-age=31536000; includeSubDomains";

    # Rate limiting
    limit_req_zone $binary_remote_addr zone=api:10m rate=10r/s;

    location / {
        limit_req zone=api burst=20 nodelay;
        proxy_pass http://app_servers;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

## Performance Optimization

### Connection Pooling

```python
# Optimized connection management
import asyncio
from asyncio import Queue
from contextlib import asynccontextmanager

class ConnectionPool:
    def __init__(self, max_connections: int = 10):
        self.pool = Queue(maxsize=max_connections)
        self.active_connections = 0
        self.max_connections = max_connections

    @asynccontextmanager
    async def get_connection(self):
        if self.pool.empty() and self.active_connections < self.max_connections:
            connection = await self.create_connection()
            self.active_connections += 1
        else:
            connection = await self.pool.get()

        try:
            yield connection
        finally:
            await self.pool.put(connection)

    async def create_connection(self):
        # Create new Milvus/API connection
        return MilvusConnection()
```

### Caching Strategy

```python
import redis
from functools import wraps
import json
import hashlib

redis_client = redis.Redis(host='localhost', port=6379, decode_responses=True)

def cache_result(ttl: int = 3600):
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            # Create cache key
            cache_key = hashlib.md5(
                f"{func.__name__}:{str(args)}:{str(kwargs)}".encode()
            ).hexdigest()

            # Try to get from cache
            cached = redis_client.get(cache_key)
            if cached:
                return json.loads(cached)

            # Execute function and cache result
            result = await func(*args, **kwargs)
            redis_client.setex(cache_key, ttl, json.dumps(result))
            return result
        return wrapper
    return decorator

@cache_result(ttl=1800)  # Cache for 30 minutes
async def generate_similar_code(prompt: str):
    # Expensive operation
    return await expensive_code_generation(prompt)
```

## Monitoring & Alerting

### Application Monitoring

```python
import logging
import time
from functools import wraps
import prometheus_client

# Metrics
REQUEST_COUNT = prometheus_client.Counter('requests_total', 'Total requests', ['method', 'endpoint'])
REQUEST_DURATION = prometheus_client.Histogram('request_duration_seconds', 'Request duration')
ERROR_COUNT = prometheus_client.Counter('errors_total', 'Total errors', ['error_type'])

def monitor_performance(func):
    @wraps(func)
    async def wrapper(*args, **kwargs):
        start_time = time.time()

        try:
            result = await func(*args, **kwargs)
            REQUEST_COUNT.labels(method='POST', endpoint=func.__name__).inc()
            return result
        except Exception as e:
            ERROR_COUNT.labels(error_type=type(e).__name__).inc()
            logging.error(f"Error in {func.__name__}: {str(e)}")
            raise
        finally:
            REQUEST_DURATION.observe(time.time() - start_time)

    return wrapper
```

### Health Checks

```python
@app.get("/health")
async def health_check():
    checks = {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "version": "1.0.0",
        "checks": {}
    }

    # Database connectivity
    try:
        utility.get_connection().is_connected
        checks["checks"]["milvus"] = "healthy"
    except Exception:
        checks["checks"]["milvus"] = "unhealthy"
        checks["status"] = "degraded"

    # API connectivity
    try:
        # Test WatsonX API
        response = await test_watsonx_connection()
        checks["checks"]["watsonx"] = "healthy"
    except Exception:
        checks["checks"]["watsonx"] = "unhealthy"
        checks["status"] = "degraded"

    return checks
```

### Alerting Configuration

```yaml
# alertmanager.yml
route:
  group_by: ["alertname"]
  group_wait: 10s
  group_interval: 10s
  repeat_interval: 1h
  receiver: "webhook"

receivers:
  - name: "webhook"
    slack_configs:
      - api_url: "YOUR_SLACK_WEBHOOK_URL"
        channel: "#alerts"
        title: "ISC-CodeConnect Alert"
        text: "{{ range .Alerts }}{{ .Annotations.summary }}{{ end }}"

# Prometheus rules
groups:
  - name: isc-code-connect
    rules:
      - alert: HighErrorRate
        expr: rate(errors_total[5m]) > 0.1
        for: 5m
        annotations:
          summary: "High error rate detected"

      - alert: HighResponseTime
        expr: histogram_quantile(0.95, request_duration_seconds) > 2
        for: 5m
        annotations:
          summary: "High response time detected"
```

## Code Security

### Static Analysis

```yaml
# .github/workflows/security.yml
name: Security Scan

on: [push, pull_request]

jobs:
  security:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3

      - name: Run Bandit Security Scan
        run: |
          pip install bandit
          bandit -r src/ -f json -o bandit-report.json

      - name: Run Safety Check
        run: |
          pip install safety
          safety check --json --output safety-report.json

      - name: Run Semgrep
        run: |
          pip install semgrep
          semgrep --config=auto --json --output=semgrep-report.json src/
```

### Dependency Management

```bash
# Regular security updates
pip-audit  # Check for known vulnerabilities
pip install --upgrade pip
pip install --upgrade -r requirements.txt

# Pin versions in production
pip freeze > requirements-prod.txt
```

## Compliance

### Data Privacy

- Implement data retention policies
- Provide data deletion capabilities
- Log access to sensitive data
- Regular privacy impact assessments

### Audit Logging

```python
import structlog

audit_logger = structlog.get_logger("audit")

def audit_log(action: str, user_id: str, resource: str, result: str):
    audit_logger.info(
        "audit_event",
        action=action,
        user_id=user_id,
        resource=resource,
        result=result,
        timestamp=datetime.utcnow().isoformat(),
        ip_address=request.client.host
    )

# Usage
@app.post("/generate")
async def generate_code(request: Request, payload: GenerationRequest, user=Depends(get_current_user)):
    try:
        result = await agent_service.generate(payload)
        audit_log("code_generation", user.id, f"language:{payload.language}", "success")
        return result
    except Exception as e:
        audit_log("code_generation", user.id, f"language:{payload.language}", "failure")
        raise
```

## Quick Security Checklist

### Pre-deployment Checklist

- [ ] All secrets stored securely (no hardcoded credentials)
- [ ] Input validation implemented for all endpoints
- [ ] Rate limiting configured
- [ ] HTTPS/TLS enabled
- [ ] Security headers configured
- [ ] Error messages don't leak sensitive information
- [ ] Logging configured for security events
- [ ] Dependencies scanned for vulnerabilities
- [ ] Access controls implemented
- [ ] Monitoring and alerting configured

### Regular Security Tasks

- [ ] Monthly dependency updates
- [ ] Quarterly access review
- [ ] Annual security assessment
- [ ] Regular backup testing
- [ ] Log analysis and review
- [ ] Performance monitoring
- [ ] Incident response plan updates

## Related Documentation

- [🏗️ Architecture Deep Dive](wiki-Architecture-Deep-Dive.md) - System architecture
- [🔧 Development Guide](wiki-Development-Guide.md) - Development setup
- [📡 API Documentation](wiki-API-Documentation.md) - API security
- [🗄️ Vector Database Guide](wiki-Vector-Database-Guide.md) - Milvus security
- [❓ FAQ & Troubleshooting](wiki-FAQ-and-Troubleshooting.md) - Security troubleshooting

## Support

For security concerns or questions:

- Create an issue in the repository
- Contact the security team
- Review the [Contributing Guidelines](wiki-Contributing.md)
