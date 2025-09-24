# FAQ and Troubleshooting

## Overview

This page provides solutions to common issues, frequently asked questions, and troubleshooting guides for the ISC-CodeConnect agent system.

## Table of Contents

- [Quick Troubleshooting](#quick-troubleshooting)
- [Installation Issues](#installation-issues)
- [Configuration Problems](#configuration-problems)
- [API & Agent Issues](#api--agent-issues)
- [Vector Database Issues](#vector-database-issues)
- [Performance Issues](#performance-issues)
- [Authentication & Security](#authentication--security)
- [Development Issues](#development-issues)
- [Frequently Asked Questions](#frequently-asked-questions)
- [Getting Additional Help](#getting-additional-help)

## Quick Troubleshooting

### Health Check Commands

```bash
# Check system health
curl http://localhost:8000/health

# Check environment variables
echo $WATSONX_API_KEY
echo $MILVUS_URI
echo $GITHUB_TOKEN

# Check service status
docker-compose ps
kubectl get pods -n isc-code-connect

# Check logs
tail -f logs/app.log
docker-compose logs -f app
```

### Common Quick Fixes

```bash
# Restart services
docker-compose restart
# or
systemctl restart isc-code-connect

# Clear cache
redis-cli FLUSHALL
# or
rm -rf __pycache__/
rm -rf .pytest_cache/

# Reset virtual environment
deactivate
rm -rf venv/
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Installation Issues

### Python Version Compatibility

**Problem**: `ERROR: Python 3.x is not supported`

```bash
# Solution: Check Python version
python --version
python3 --version

# Install correct Python version (3.10-3.12)
# macOS
brew install python@3.12

# Ubuntu
sudo apt update
sudo apt install python3.12 python3.12-venv

# Create virtual environment with specific version
python3.12 -m venv venv
source venv/bin/activate
```

### Package Installation Failures

**Problem**: `pip install` fails with dependency conflicts

```bash
# Solution 1: Clean installation
pip cache purge
pip install --no-cache-dir -r requirements.txt

# Solution 2: Use pip-tools for dependency resolution
pip install pip-tools
pip-compile requirements.in
pip-sync requirements.txt

# Solution 3: Install packages individually
pip install --upgrade pip setuptools wheel
pip install fastapi uvicorn
pip install pymilvus
pip install ibm-watsonx-ai
```

### Docker Issues

**Problem**: Docker build fails or containers won't start

```bash
# Check Docker daemon
docker --version
docker info

# Clean Docker cache
docker system prune -a

# Rebuild without cache
docker-compose build --no-cache

# Check container logs
docker-compose logs app
docker logs <container_id>

# Fix permission issues (Linux)
sudo usermod -aG docker $USER
newgrp docker
```

## Configuration Problems

### Environment Variables Not Loading

**Problem**: Application can't find environment variables

```bash
# Solution 1: Check .env file location
ls -la .env
cat .env

# Solution 2: Source environment manually
export WATSONX_API_KEY="your-key"
export MILVUS_URI="your-uri"
source .env

# Solution 3: Use python-dotenv explicitly
pip install python-dotenv
```

```python
# In your settings.py
from dotenv import load_dotenv
load_dotenv()  # Load .env file

import os
WATSONX_API_KEY = os.getenv("WATSONX_API_KEY")
if not WATSONX_API_KEY:
    raise ValueError("WATSONX_API_KEY environment variable not set")
```

### Invalid Configuration Values

**Problem**: Configuration validation errors

```python
# Check configuration format
from src.config.settings import Settings

try:
    settings = Settings()
    print("Configuration valid")
except Exception as e:
    print(f"Configuration error: {e}")

# Common fixes:
# 1. Check boolean values (true/false, not True/False in .env)
DEBUG=true  # not DEBUG=True

# 2. Check URL formats
MILVUS_URI=http://localhost:19530  # include protocol

# 3. Check file paths
DOCS_PATH=/absolute/path/to/docs  # use absolute paths
```

## API & Agent Issues

### WatsonX API Connection Errors

**Problem**: `ConnectionError: Unable to connect to WatsonX API`

```python
# Diagnosis script
import requests
import os

def test_watsonx_connection():
    api_key = os.getenv("WATSONX_API_KEY")
    if not api_key:
        print("❌ WATSONX_API_KEY not set")
        return

    try:
        # Test basic connectivity
        response = requests.get(
            "https://us-south.ml.cloud.ibm.com/ml/v1/deployments",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=10
        )
        print(f"✅ API Response: {response.status_code}")
    except requests.exceptions.ConnectTimeout:
        print("❌ Connection timeout - check network/firewall")
    except requests.exceptions.ConnectionError:
        print("❌ Connection error - check URL and network")
    except Exception as e:
        print(f"❌ Error: {e}")

test_watsonx_connection()
```

**Solutions**:

```bash
# 1. Check API key format
echo $WATSONX_API_KEY | wc -c  # Should be reasonable length

# 2. Test network connectivity
curl -I https://us-south.ml.cloud.ibm.com

# 3. Check firewall/proxy settings
export HTTP_PROXY=http://proxy:8080
export HTTPS_PROXY=http://proxy:8080

# 4. Verify IBM Cloud authentication
ibmcloud login
ibmcloud iam api-key-get your-key-name
```

### Agent Response Issues

**Problem**: Agents return empty or incorrect responses

```python
# Debug agent behavior
from src.agents.granite_react_agent_autonomous import GraniteReactAgent

async def debug_agent():
    agent = GraniteReactAgent()

    # Test with simple prompt
    test_prompt = "Create a simple Python function that adds two numbers"

    try:
        response = await agent.process_request(test_prompt)
        print(f"Response length: {len(response)}")
        print(f"Response preview: {response[:200]}...")

        if not response:
            print("❌ Empty response - check model configuration")
        elif "error" in response.lower():
            print("❌ Error in response - check API key and model access")
        else:
            print("✅ Agent working correctly")

    except Exception as e:
        print(f"❌ Agent error: {e}")
        print(f"Error type: {type(e)}")

# Run in async context
import asyncio
asyncio.run(debug_agent())
```

### Rate Limiting Issues

**Problem**: `429 Too Many Requests` errors

```python
# Implement exponential backoff
import time
import random
from functools import wraps

def retry_with_backoff(max_retries=3, base_delay=1):
    def decorator(func):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return await func(*args, **kwargs)
                except RateLimitError:
                    if attempt == max_retries - 1:
                        raise

                    delay = base_delay * (2 ** attempt) + random.uniform(0, 1)
                    print(f"Rate limited, retrying in {delay:.2f}s...")
                    await asyncio.sleep(delay)

        return wrapper
    return decorator

@retry_with_backoff()
async def call_api():
    # Your API call here
    pass
```

## Vector Database Issues

### Milvus Connection Problems

**Problem**: `Cannot connect to Milvus server`

```python
# Comprehensive Milvus diagnostic
from pymilvus import connections, utility

def diagnose_milvus():
    try:
        # Test connection
        connections.connect(
            alias="default",
            host="localhost",  # or your Milvus host
            port="19530"
        )

        if utility.get_connection().is_connected:
            print("✅ Milvus connection successful")

            # Test basic operations
            collections = utility.list_collections()
            print(f"✅ Collections: {collections}")

        else:
            print("❌ Milvus connection failed")

    except Exception as e:
        print(f"❌ Milvus error: {e}")
        print("Common solutions:")
        print("1. Check if Milvus server is running")
        print("2. Verify host and port configuration")
        print("3. Check network connectivity")
        print("4. Verify authentication credentials")

diagnose_milvus()
```

**Common Solutions**:

```bash
# 1. Start Milvus server
docker-compose up -d milvus-standalone
# or
kubectl apply -f milvus-deployment.yaml

# 2. Check Milvus logs
docker logs milvus-standalone
kubectl logs -l app=milvus

# 3. Test connectivity
telnet localhost 19530
# or
nc -zv localhost 19530

# 4. Reset Milvus data (development only)
docker-compose down
docker volume rm milvus_volume
docker-compose up -d
```

### Collection Schema Issues

**Problem**: Schema mismatch or collection creation errors

```python
# Fix collection schema
from pymilvus import Collection, CollectionSchema, FieldSchema, DataType

def recreate_collection(collection_name: str):
    try:
        # Drop existing collection
        if utility.has_collection(collection_name):
            collection = Collection(collection_name)
            collection.drop()
            print(f"Dropped existing collection: {collection_name}")

        # Create new schema
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=1536),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="metadata", dtype=DataType.VARCHAR, max_length=32768)
        ]

        schema = CollectionSchema(fields, "Code embedding collection")
        collection = Collection(collection_name, schema)

        print(f"✅ Created collection: {collection_name}")
        return collection

    except Exception as e:
        print(f"❌ Collection error: {e}")
        return None

# Usage
recreate_collection("code_embeddings")
```

## Performance Issues

### Slow Response Times

**Problem**: API responses are taking too long

```python
# Performance profiling
import time
import cProfile
import asyncio

async def profile_request():
    profiler = cProfile.Profile()
    profiler.enable()

    start_time = time.time()

    # Your slow operation here
    result = await slow_agent_call()

    end_time = time.time()
    profiler.disable()

    print(f"Request took: {end_time - start_time:.2f} seconds")
    profiler.print_stats(sort='cumulative')

    return result
```

**Solutions**:

```python
# 1. Implement caching
from functools import lru_cache
import redis

redis_client = redis.Redis(host='localhost', port=6379)

@lru_cache(maxsize=128)
def cached_embedding_search(query: str):
    # Expensive embedding search
    return search_results

# 2. Use async/await properly
async def optimized_agent_call():
    # Run independent operations concurrently
    embeddings_task = asyncio.create_task(get_embeddings(query))
    context_task = asyncio.create_task(get_context(query))

    embeddings = await embeddings_task
    context = await context_task

    return generate_response(embeddings, context)

# 3. Optimize database queries
def optimized_vector_search(query_vector, limit=5):
    search_params = {
        "metric_type": "COSINE",
        "offset": 0,
        "ignore_growing": False,
        "params": {"nprobe": 10}  # Tune for speed vs accuracy
    }

    return collection.search(
        data=[query_vector],
        anns_field="embedding",
        param=search_params,
        limit=limit,
        output_fields=["text", "metadata"]
    )
```

### Memory Issues

**Problem**: High memory usage or out-of-memory errors

```python
# Memory monitoring
import psutil
import gc

def monitor_memory():
    process = psutil.Process()
    memory_info = process.memory_info()

    print(f"RSS: {memory_info.rss / 1024 / 1024:.2f} MB")
    print(f"VMS: {memory_info.vms / 1024 / 1024:.2f} MB")
    print(f"Memory percent: {process.memory_percent():.2f}%")

    # Force garbage collection
    gc.collect()

# Memory optimization
def optimize_memory():
    # 1. Use generators instead of lists
    def read_large_file(filename):
        with open(filename, 'r') as f:
            for line in f:
                yield line.strip()

    # 2. Delete large objects explicitly
    large_data = None
    del large_data
    gc.collect()

    # 3. Use connection pooling
    # See Performance Optimization in Security guide
```

## Authentication & Security

### JWT Token Issues

**Problem**: Token validation errors

```python
# Debug JWT tokens
import jwt
import datetime

def debug_jwt_token(token: str):
    try:
        # Decode without verification (for debugging only)
        decoded = jwt.decode(token, options={"verify_signature": False})
        print(f"Token payload: {decoded}")

        # Check expiration
        exp = decoded.get('exp')
        if exp:
            exp_date = datetime.datetime.fromtimestamp(exp)
            now = datetime.datetime.now()

            if exp_date < now:
                print("❌ Token expired")
            else:
                print(f"✅ Token valid until: {exp_date}")

    except jwt.InvalidTokenError as e:
        print(f"❌ Invalid token: {e}")

# Usage
debug_jwt_token("your-jwt-token-here")
```

### Permission Denied Errors

**Problem**: 403 Forbidden responses

```python
# Check user permissions
def check_permissions(user_id: str, required_role: str):
    user = get_user(user_id)

    print(f"User: {user.email}")
    print(f"Current role: {user.role}")
    print(f"Required role: {required_role}")

    if user.role == required_role:
        print("✅ Permission granted")
    else:
        print("❌ Permission denied")
        print(f"Contact admin to upgrade role from {user.role} to {required_role}")
```

## Development Issues

### Import Errors

**Problem**: `ModuleNotFoundError` or import issues

```bash
# Solution 1: Check Python path
python -c "import sys; print('\n'.join(sys.path))"

# Solution 2: Install in development mode
pip install -e .

# Solution 3: Add project root to PYTHONPATH
export PYTHONPATH="${PYTHONPATH}:$(pwd)"

# Solution 4: Use absolute imports
# Instead of: from agents import GraniteAgent
# Use: from src.agents.granite_react_agent_autonomous import GraniteReactAgent
```

### Testing Issues

**Problem**: Tests fail or can't find fixtures

```bash
# Run tests with verbose output
pytest -v tests/

# Run specific test
pytest tests/test_simple.py::test_function_name -v

# Run with coverage
pytest --cov=src tests/

# Debug test imports
python -m pytest tests/ --tb=long
```

### IDE/Editor Issues

**Problem**: VS Code not recognizing project structure

```json
// .vscode/settings.json
{
  "python.defaultInterpreterPath": "./venv/bin/python",
  "python.linting.enabled": true,
  "python.linting.pylintEnabled": true,
  "python.testing.pytestEnabled": true,
  "python.testing.pytestArgs": ["tests"],
  "python.analysis.extraPaths": ["./src"]
}
```

## Frequently Asked Questions

### General Questions

**Q: What is the ISC-CodeConnect agent system?**
A: It's an AI-powered code generation and analysis system that uses IBM WatsonX and vector databases to help with Salesforce development tasks.

**Q: Which programming languages are supported?**
A: Currently supports Apex, JavaScript, Java, and Python, with plans to expand to additional languages.

**Q: Can I use this system offline?**
A: No, the system requires internet connectivity to access IBM WatsonX APIs and the vector database.

### Technical Questions

**Q: How do I change the AI model used?**
A: Update the model configuration in `src/config/settings.py`:

```python
WATSONX_MODEL_ID = "meta-llama/llama-2-70b-chat"  # Change this
```

**Q: How do I add custom retrieval sources?**
A: Implement a new retriever in `src/retrievers/` following the base retriever interface:

```python
from src.retrievers.base_retriever import BaseRetriever

class CustomRetriever(BaseRetriever):
    async def retrieve(self, query: str) -> List[Document]:
        # Your custom retrieval logic
        return documents
```

**Q: How do I scale the system for production?**
A: See the [Performance & Monitoring](wiki-Performance-and-Monitoring.md) guide for scaling strategies.

### Troubleshooting Questions

**Q: Why are my API calls slow?**
A: Common causes:

1. Network latency to IBM WatsonX
2. Large prompt sizes
3. No caching implementation
4. Inefficient vector searches

See [Performance Issues](#performance-issues) section above.

**Q: How do I backup my vector database?**
A: For Milvus:

```bash
# Create backup
curl -X POST "http://localhost:9091/api/v1/backup" \
     -H "Content-Type: application/json" \
     -d '{"collection_name": "code_embeddings"}'

# Restore backup
curl -X POST "http://localhost:9091/api/v1/restore" \
     -H "Content-Type: application/json" \
     -d '{"collection_name": "code_embeddings", "backup_name": "backup_20240101"}'
```

## Error Code Reference

### HTTP Status Codes

- `400` - Bad Request: Invalid input parameters
- `401` - Unauthorized: Missing or invalid authentication
- `403` - Forbidden: Insufficient permissions
- `429` - Too Many Requests: Rate limit exceeded
- `500` - Internal Server Error: System error
- `503` - Service Unavailable: External service down

### Application Error Codes

- `AGT001` - Agent initialization failed
- `AGT002` - Agent processing timeout
- `VDB001` - Vector database connection error
- `VDB002` - Collection not found
- `API001` - WatsonX API error
- `API002` - Invalid API response format

## Getting Additional Help

### Support Channels

1. **GitHub Issues**: Create an issue for bugs or feature requests
2. **Documentation**: Check the full [Wiki](wiki-Home.md)
3. **Community**: Join our developer community
4. **Enterprise Support**: Contact IBM support for enterprise customers

### Creating Effective Bug Reports

Include the following information:

```
1. Environment:
   - OS and version
   - Python version
   - Package versions (pip list)

2. Steps to reproduce:
   - Exact commands run
   - Input data used
   - Expected vs actual behavior

3. Logs and error messages:
   - Full error stack traces
   - Relevant log entries
   - Configuration (sanitized)

4. Attempts to fix:
   - What troubleshooting steps were tried
   - Results of each attempt
```

### Development Setup for Contributors

```bash
# Clone and setup for development
git clone https://github.com/your-org/isc-code-connect-agent.git
cd isc-code-connect-agent

# Create development environment
python -m venv venv-dev
source venv-dev/bin/activate

# Install with development dependencies
pip install -e ".[dev]"

# Run tests
pytest

# Run linting
flake8 src/
black src/
mypy src/
```

## Related Documentation

- [🏠 Home](wiki-Home.md) - Wiki overview
- [🚀 Getting Started](wiki-Getting-Started.md) - Initial setup
- [🔧 Development Guide](wiki-Development-Guide.md) - Development workflow
- [📊 Performance & Monitoring](wiki-Performance-and-Monitoring.md) - Performance optimization
- [🔒 Security & Best Practices](wiki-Security-and-Best-Practices.md) - Security configuration
- [🤝 Contributing](wiki-Contributing.md) - Contribution guidelines

## Quick Reference Commands

```bash
# System health check
curl http://localhost:8000/health

# View logs
tail -f logs/app.log

# Restart services
docker-compose restart

# Run diagnostics
python -m src.utils.diagnostics

# Clear cache
redis-cli FLUSHALL

# Test configuration
python -c "from src.config.settings import Settings; Settings()"

# Memory usage
python -c "import psutil; print(f'Memory: {psutil.virtual_memory().percent}%')"
```

---

_Last updated: [Current Date]_  
_For immediate assistance with critical issues, contact the development team._
