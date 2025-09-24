# 🚀 Getting Started with ISC-CodeConnect

> **Your step-by-step guide to setting up and running the Multi-Agent RAG Salesforce Code Assistant**

---

## 📋 Prerequisites

Before setting up ISC-CodeConnect, ensure you have the following components ready:

### System Requirements

- **Python 3.10+** (recommended: 3.12)
- **Node.js 18+** (for frontend components)
- **Git** for repository management
- **8GB+ RAM** (recommended for optimal performance)
- **2GB+ available disk space**

### Required Services & Accounts

- **IBM WatsonX.ai Account** with Granite model access
- **GitHub Account** (for repository management and MCP integration)
- **IBM CIO Milvus Access** (production vector database)
  - Milvus endpoint configuration
  - Valid authentication credentials
- **JIRA Integration** (optional, for enhanced workflow)

### Environment Variables

You'll need to configure the following environment variables:

```bash
# IBM WatsonX.ai Configuration
WATSONX_PROJECT_ID="your-project-id"
WATSONX_API_KEY="your-api-key"
WATSONX_URL="https://us-south.ml.cloud.ibm.com"

# Milvus Vector Database (IBM CIO)
MILVUS_HOST="your-milvus-endpoint"
MILVUS_PORT="19530"
MILVUS_USER="your-username"
MILVUS_PASSWORD="your-password"
MILVUS_SECURE="true"

# GitHub Integration
GITHUB_TOKEN="your-github-token"
GITHUB_OWNER="your-organization"
GITHUB_REPO="your-repository"

# Optional: JIRA Integration
JIRA_SERVER="your-jira-instance"
JIRA_USERNAME="your-username"
JIRA_API_TOKEN="your-api-token"
```

---

## 🛠️ Installation Guide

### Step 1: Clone the Repository

```bash
# Clone the repository
git clone https://github.com/your-org/isc-code-connect-agent.git
cd isc-code-connect-agent
```

### Step 2: Backend Setup (Python)

```bash
# Create and activate virtual environment
python -m venv react-agent
source react-agent/bin/activate  # On Windows: react-agent\Scripts\activate

# Install Python dependencies
pip install -r requirements.txt

# Verify installation
python -c "import langchain; import watsonx_langchain; print('✅ Dependencies installed successfully')"
```

### Step 3: Frontend Setup (Optional)

```bash
# Navigate to frontend directory
cd frontend

# Install Node.js dependencies
npm install

# Build the frontend
npm run build

# Return to root directory
cd ..
```

### Step 4: Environment Configuration

```bash
# Copy environment template
cp .env.example .env

# Edit the .env file with your credentials
nano .env  # or use your preferred editor
```

### Step 5: Vector Database Setup

```bash
# Test Milvus connection
python -c "
from src.retrievers.milvus_manager import MilvusManager
manager = MilvusManager()
if manager.health_check():
    print('✅ Milvus connection successful')
else:
    print('❌ Milvus connection failed')
"
```

---

## 🏃‍♂️ First Run

### Quick Start with the Assistant

```bash
# Start the main assistant
python run_assistant.py

# Example interaction:
# User: "Generate a test class for Account trigger"
# Assistant: [Multi-agent pipeline processes the request]
```

### API Server Mode

```bash
# Start the FastAPI server
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# Test the health endpoint
curl http://localhost:8000/health
```

### Interactive Development Mode

```bash
# Start development mode with auto-reload
./dev.sh

# This starts:
# - FastAPI server with hot reload
# - Frontend development server (if available)
# - Logging and debugging enabled
```

---

## 🧪 Verification & Testing

### 1. System Health Check

```bash
# Run comprehensive system test
python -m tests.test_simple

# Expected output:
# ✅ WatsonX.ai connection: OK
# ✅ Milvus vector database: OK
# ✅ Agent initialization: OK
# ✅ Pipeline execution: OK
```

### 2. Agent Pipeline Test

```bash
# Test agent pipeline with simple query
curl -X POST "http://localhost:8000/api/v1/sessions" \
  -H "Content-Type: application/json" \
  -d '{"session_id": "test-session"}'

curl -X POST "http://localhost:8000/api/v1/sessions/test-session/query" \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the best practices for Apex testing?"}'
```

### 3. Vector Database Query Test

```bash
# Test retrieval system
python -c "
from src.retrievers.retriever_factory import RetrieverFactory
factory = RetrieverFactory()
retriever = factory.get_retriever('apex_best_practices')
results = retriever.get_relevant_documents('testing patterns')
print(f'✅ Retrieved {len(results)} relevant documents')
"
```

---

## 🎯 Your First Query

### Example 1: Code Generation

```python
# Using the Python API
from src.agents.supervisor import SupervisorAgent

supervisor = SupervisorAgent()
response = supervisor.process_query(
    "Generate an Apex class for handling Account validation with proper error handling"
)
print(response)
```

### Example 2: Test Generation

```bash
# Using the REST API
curl -X POST "http://localhost:8000/api/v1/sessions/my-session/query" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Create test methods for the ContactController class",
    "context": {
      "file_type": "apex_test",
      "class_name": "ContactController"
    }
  }'
```

### Example 3: LWC Component

```javascript
// Frontend integration example
const response = await fetch("/api/v1/sessions/lwc-session/query", {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    query: "Generate a Lightning Web Component for contact management",
    options: { include_tests: true, include_documentation: true },
  }),
});
```

---

## 🔧 Configuration Customization

### Agent Behavior Configuration

```yaml
# config/agent_config.yaml
supervisor:
  max_iterations: 10
  timeout_seconds: 300

research_agent:
  max_documents: 20
  similarity_threshold: 0.7

code_generation:
  include_comments: true
  follow_best_practices: true
  generate_tests: true
```

### Vector Database Collections

```python
# Available collections for retrieval
COLLECTIONS = {
    "apex_best_practices": "Apex coding standards and patterns",
    "test_patterns": "Test class templates and examples",
    "lwc_components": "Lightning Web Component patterns",
    "trigger_patterns": "Apex trigger best practices",
    "integration_patterns": "API and integration examples"
}
```

---

## ⚠️ Common Setup Issues

### Issue 1: WatsonX.ai Connection Failed

```bash
# Verify credentials
curl -X POST "https://iam.cloud.ibm.com/identity/token" \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "grant_type=urn:iam:params:oauth:grant-type:apikey&apikey=YOUR_API_KEY"

# Solution: Check API key and project ID
```

### Issue 2: Milvus Connection Timeout

```python
# Test connection with detailed logging
import logging
logging.basicConfig(level=logging.DEBUG)

from src.retrievers.milvus_manager import MilvusManager
manager = MilvusManager()
manager.health_check()

# Common solutions:
# - Verify network connectivity to IBM CIO Milvus
# - Check firewall settings
# - Validate authentication credentials
```

### Issue 3: Agent Pipeline Errors

```bash
# Enable debug logging
export LOG_LEVEL=DEBUG
python run_assistant.py

# Check logs in: logs/agent_debug.log
```

---

## 📚 Next Steps

### Explore the Documentation

- **[Agent System Overview](Agent-System-Overview)** - Understanding the multi-agent architecture
- **[API Documentation](API-Documentation)** - Complete REST API reference
- **[Vector Database Guide](Vector-Database-Guide)** - Milvus setup and optimization

### Try Advanced Features

- **[Use Cases and Examples](Use-Cases-and-Examples)** - Practical tutorials and workflows
- **[Development Guide](Development-Guide)** - Contributing and extending the system
- **[Security Best Practices](Security-and-Best-Practices)** - Production deployment guidelines

### Join the Community

- **[Contributing Guidelines](Contributing)** - How to contribute to the project
- **[Support and Community](Support)** - Get help and connect with other users

---

## 🆘 Need Help?

If you encounter issues during setup:

1. **Check the [FAQ & Troubleshooting](FAQ-and-Troubleshooting)** page
2. **Review the logs** in the `logs/` directory
3. **Test individual components** using the verification scripts above
4. **Reach out for support** via our [Support channels](Support)

---

_Ready to start building with ISC-CodeConnect? Let's move on to exploring the [Agent System](Agent-System-Overview)!_ 🚀
