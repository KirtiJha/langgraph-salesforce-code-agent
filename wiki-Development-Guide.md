# 🔧 Development Guide

> **Complete guide for developers and contributors working with ISC-CodeConnect**

---

## 🎯 Development Overview

ISC-CodeConnect is built for extensibility and collaborative development. This guide covers everything from setting up your development environment to contributing new agents and features.

### 🧩 **Development Philosophy**

- **Modular Design**: Components are loosely coupled and independently testable
- **Agent-First Architecture**: New features are typically implemented as specialized agents
- **Configuration-Driven**: Behavior changes through configuration, not code modification
- **Test-Driven Development**: Comprehensive testing at unit, integration, and system levels
- **Documentation-First**: All features include comprehensive documentation

---

## 🚀 Development Environment Setup

### 📋 **Prerequisites**

- **Python 3.10+** (recommended: 3.12)
- **Node.js 18+** (for frontend development)
- **Docker & Docker Compose** (for local services)
- **Git** with proper SSH/GPG setup
- **IDE/Editor**: VS Code with Python extension recommended

### 🛠️ **Initial Setup**

```bash
# 1. Clone and setup repository
git clone https://github.com/your-org/isc-code-connect-agent.git
cd isc-code-connect-agent

# 2. Create development environment
python -m venv react-agent
source react-agent/bin/activate  # On Windows: react-agent\Scripts\activate

# 3. Install development dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt

# 4. Install pre-commit hooks
pre-commit install

# 5. Setup environment variables
cp .env.example .env.dev
# Edit .env.dev with your development credentials

# 6. Install frontend dependencies (if working on UI)
cd frontend
npm install
cd ..
```

### 🐳 **Local Development with Docker**

```yaml
# docker-compose.dev.yml
version: '3.8'
services:
  app:
    build:
      context: .
      target: development
    ports:
      - "8000:8000"
    volumes:
      - .:/app
      - ./logs:/app/logs
    environment:
      - LOG_LEVEL=DEBUG
      - ENVIRONMENT=development
    env_file:
      - .env.dev
    command: uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

  redis:
    image: redis:7-alpine
    ports:
      - "6379:6379"

  milvus-standalone:
    image: milvusdb/milvus:latest
    ports:
      - "19530:19530"
    environment:
      ETCD_ENDPOINTS: etcd:2379
      MINIO_ADDRESS: minio:9000
    depends_on:
      - etcd
      - minio

# Start development environment
docker-compose -f docker-compose.dev.yml up -d
```

---

## 🏗️ Project Structure Deep Dive

### 📁 **Core Directory Structure**

```
isc-code-connect-agent/
├── api/                      # FastAPI application
│   ├── main.py              # API entry point
│   ├── models.py            # Pydantic models
│   ├── streaming.py         # Streaming response handlers
│   └── github_agent*.py     # GitHub integration agents
├── src/                     # Core application logic
│   ├── agents/              # Agent implementations
│   │   ├── base_agent.py    # Abstract base agent
│   │   ├── supervisor.py    # Central orchestrator
│   │   ├── router.py        # Query routing
│   │   └── specialized/     # Domain-specific agents
│   ├── config/              # Configuration management
│   │   ├── settings.py      # Application settings
│   │   └── agent_config.py  # Agent-specific configurations
│   ├── core/                # Core utilities and services
│   │   ├── session_manager.py
│   │   ├── performance_monitor.py
│   │   └── error_handler.py
│   ├── prompts/             # LLM prompt templates
│   │   ├── agent_prompts.py
│   │   └── generation_prompts.py
│   ├── retrievers/          # Vector database integration
│   │   ├── milvus_manager.py
│   │   ├── retriever_factory.py
│   │   └── collection_schemas.py
│   └── utils/               # Utility functions
├── tests/                   # Test suite
│   ├── unit/               # Unit tests
│   ├── integration/        # Integration tests
│   └── e2e/               # End-to-end tests
├── docs/                   # Project documentation
├── frontend/               # React frontend (optional)
├── deploy/                 # Deployment configurations
└── scripts/               # Development and deployment scripts
```

### 🎯 **Agent Development Structure**

```python
# src/agents/example_agent.py - Template for new agents
from typing import Dict, List, Optional
from src.agents.base_agent import BaseAgent
from src.config.settings import settings

class ExampleAgent(BaseAgent):
    """
    Template agent for demonstration purposes.

    This agent shows the standard structure and patterns
    for implementing new specialized agents.
    """

    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config or settings.example_agent_config)

        # Agent-specific initialization
        self.specialized_tools = self._initialize_tools()
        self.validation_rules = self._load_validation_rules()

    async def process(self, input_data: Dict, context: Dict) -> Dict:
        """
        Main processing method - must be implemented by all agents.

        Args:
            input_data: The input query/request data
            context: Session and historical context

        Returns:
            Structured response dictionary
        """
        try:
            # Phase 1: Input validation and preprocessing
            validated_input = await self._validate_input(input_data)

            # Phase 2: Context enrichment
            enriched_context = await self._enrich_context(context, validated_input)

            # Phase 3: Core processing
            result = await self._execute_core_logic(validated_input, enriched_context)

            # Phase 4: Output validation and formatting
            formatted_output = await self._format_output(result)

            return formatted_output

        except Exception as e:
            return await self._handle_error(e, input_data, context)

    async def _validate_input(self, input_data: Dict) -> Dict:
        """Validate and preprocess input data"""
        # Implementation specific to agent requirements
        pass

    async def _enrich_context(self, context: Dict, input_data: Dict) -> Dict:
        """Enrich context with agent-specific information"""
        # Retrieve relevant context from vector database
        # Add agent-specific context elements
        pass

    async def _execute_core_logic(self, input_data: Dict, context: Dict) -> Dict:
        """Execute the main agent logic"""
        # Core agent functionality implementation
        pass

    async def _format_output(self, result: Dict) -> Dict:
        """Format output according to agent standards"""
        return {
            "agent": self.__class__.__name__,
            "timestamp": datetime.utcnow().isoformat(),
            "result": result,
            "metadata": {
                "confidence_score": result.get("confidence", 0.0),
                "processing_time": result.get("duration", 0.0)
            }
        }
```

---

## 🧪 Testing Strategy

### 🎯 **Testing Pyramid**

```python
# tests/unit/test_example_agent.py - Unit test example
import pytest
import asyncio
from unittest.mock import Mock, AsyncMock
from src.agents.example_agent import ExampleAgent

class TestExampleAgent:
    """Unit tests for ExampleAgent"""

    @pytest.fixture
    def agent_config(self):
        return {
            "model": "ibm/granite-13b-chat-v2",
            "temperature": 0.1,
            "max_tokens": 1000,
            "timeout": 30
        }

    @pytest.fixture
    def agent(self, agent_config):
        return ExampleAgent(agent_config)

    @pytest.mark.asyncio
    async def test_process_valid_input(self, agent):
        """Test agent processing with valid input"""
        input_data = {
            "query": "Generate a test class for Account",
            "requirements": ["unit_tests", "best_practices"]
        }
        context = {"session_id": "test-session"}

        result = await agent.process(input_data, context)

        assert result["agent"] == "ExampleAgent"
        assert "result" in result
        assert "metadata" in result
        assert result["metadata"]["confidence_score"] >= 0.0

    @pytest.mark.asyncio
    async def test_input_validation_error(self, agent):
        """Test agent handling of invalid input"""
        input_data = {}  # Empty input
        context = {}

        result = await agent.process(input_data, context)

        assert result["error"] == "ValidationError"
        assert "message" in result
```

### 🔗 **Integration Testing**

```python
# tests/integration/test_agent_pipeline.py
import pytest
from src.agents.supervisor import SupervisorAgent
from src.retrievers.milvus_manager import MilvusManager

class TestAgentPipeline:
    """Integration tests for multi-agent pipelines"""

    @pytest.fixture
    async def supervisor(self):
        supervisor = SupervisorAgent()
        await supervisor.initialize()
        return supervisor

    @pytest.fixture
    async def milvus_manager(self):
        manager = MilvusManager()
        await manager.initialize_collections()
        return manager

    @pytest.mark.asyncio
    async def test_full_code_generation_pipeline(self, supervisor, milvus_manager):
        """Test complete code generation workflow"""

        query = "Generate an Apex class for Contact validation with test methods"
        session_id = "integration-test-session"

        # Execute full pipeline
        response = await supervisor.process_query(query, session_id)

        # Validate response structure
        assert "generated_code" in response
        assert "test_methods" in response
        assert response["status"] == "success"

        # Validate code quality
        code = response["generated_code"]
        assert "public class" in code
        assert "Contact" in code
        assert len(response["test_methods"]) > 0
```

### 🌐 **End-to-End Testing**

```python
# tests/e2e/test_api_endpoints.py
import pytest
import httpx
from fastapi.testclient import TestClient
from api.main import app

class TestAPIEndpoints:
    """End-to-end API tests"""

    @pytest.fixture
    def client(self):
        return TestClient(app)

    def test_health_endpoint(self, client):
        """Test API health check"""
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"

    def test_session_creation(self, client):
        """Test session creation and management"""
        # Create session
        response = client.post("/api/v1/sessions",
                             json={"session_id": "e2e-test"})
        assert response.status_code == 201

        # Query session
        query_response = client.post(
            "/api/v1/sessions/e2e-test/query",
            json={"query": "Generate a simple Apex class"}
        )
        assert query_response.status_code == 200
        assert "response" in query_response.json()
```

---

## 🎯 Contributing New Agents

### 🔧 **Agent Development Workflow**

#### 1. **Plan Your Agent**

```markdown
# Agent Planning Template

## Agent Name: YourSpecializedAgent

### Purpose

Brief description of what the agent does and why it's needed.

### Inputs

- Input format and structure
- Required fields and optional parameters
- Context requirements

### Outputs

- Output format and structure
- Success criteria
- Error handling approach

### Dependencies

- External services or APIs
- Vector database collections
- Other agents or tools

### Configuration

- Configurable parameters
- Default values
- Environment variables needed
```

#### 2. **Implement the Agent**

```python
# src/agents/your_specialized_agent.py
from typing import Dict, List, Optional
from src.agents.base_agent import BaseAgent

class YourSpecializedAgent(BaseAgent):
    """
    Your agent description and purpose.
    """

    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        # Agent-specific initialization

    async def process(self, input_data: Dict, context: Dict) -> Dict:
        """Implement your agent logic here"""
        # Your implementation
        pass

    # Add helper methods as needed
```

#### 3. **Write Comprehensive Tests**

```python
# tests/unit/test_your_specialized_agent.py
# tests/integration/test_your_agent_integration.py
# Include unit, integration, and edge case tests
```

#### 4. **Add Configuration**

```python
# src/config/agent_config.py
YOUR_SPECIALIZED_AGENT_CONFIG = {
    "model": "ibm/granite-13b-chat-v2",
    "temperature": 0.1,
    "max_tokens": 2000,
    "timeout": 60,
    "custom_parameter": "default_value"
}
```

#### 5. **Register with Supervisor**

```python
# src/agents/supervisor.py - Add to agent registry
def _initialize_agent_registry(self):
    self.agent_registry = {
        # Existing agents...
        "your_specialized": YourSpecializedAgent,
    }
```

#### 6. **Update Documentation**

```markdown
# docs/agents/your-specialized-agent.md

# Create comprehensive agent documentation
```

### 🔄 **Agent Integration Patterns**

#### **Vector Database Integration**

```python
# Pattern for agents that need vector retrieval
class VectorIntegratedAgent(BaseAgent):
    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        self.retriever_factory = RetrieverFactory()

    async def _gather_context(self, query: str, collection_type: str) -> List[Dict]:
        """Standard pattern for vector context retrieval"""
        retriever = self.retriever_factory.get_retriever(collection_type)
        documents = await retriever.aget_relevant_documents(query)

        return [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": doc.metadata.get("score", 0.0)
            }
            for doc in documents
        ]
```

#### **External API Integration**

```python
# Pattern for agents that integrate with external APIs
class APIIntegratedAgent(BaseAgent):
    def __init__(self, config: Optional[Dict] = None):
        super().__init__(config)
        self.http_client = self._create_http_client()
        self.rate_limiter = RateLimiter(max_calls=100, period=60)

    async def _call_external_api(self, endpoint: str, payload: Dict) -> Dict:
        """Standard pattern for external API calls"""
        async with self.rate_limiter:
            async with self.http_client.post(endpoint, json=payload) as response:
                if response.status == 200:
                    return await response.json()
                else:
                    raise APIError(f"API call failed: {response.status}")
```

---

## 🔧 Development Best Practices

### 📝 **Code Style and Standards**

#### **Python Code Standards**

```python
# Follow PEP 8 with these specific guidelines:

# 1. Import organization
from typing import Dict, List, Optional  # Standard library
import asyncio                           # Third-party
from src.agents.base_agent import BaseAgent  # Local imports

# 2. Type hints everywhere
async def process_data(input_data: Dict[str, Any],
                      context: Optional[Dict] = None) -> Dict[str, Any]:
    """Always include comprehensive docstrings"""
    pass

# 3. Error handling
try:
    result = await some_operation()
except SpecificError as e:
    logger.error(f"Operation failed: {e}", exc_info=True)
    raise ProcessingError(f"Failed to process: {e}") from e

# 4. Configuration access
from src.config.settings import settings
# Always use settings instead of direct environment access
```

#### **Documentation Standards**

```python
class ExampleAgent(BaseAgent):
    """
    Brief one-line description of the agent.

    Longer description explaining the agent's purpose, capabilities,
    and any important behavioral characteristics.

    Attributes:
        attribute_name: Description of the attribute

    Example:
        Basic usage example:

        >>> agent = ExampleAgent()
        >>> result = await agent.process(input_data, context)
        >>> print(result['status'])
        'success'
    """

    async def process(self, input_data: Dict, context: Dict) -> Dict:
        """
        Process input data and return structured response.

        Args:
            input_data: Dictionary containing the input query and parameters.
                Expected keys:
                - query (str): The main query or request
                - options (Dict, optional): Additional processing options

            context: Dictionary containing session and historical context.
                Expected keys:
                - session_id (str): Unique session identifier
                - history (List, optional): Previous interactions

        Returns:
            Dictionary containing the processed response:
            - agent (str): Name of the processing agent
            - result (Dict): Main processing result
            - metadata (Dict): Processing metadata and metrics

        Raises:
            ValidationError: If input_data format is invalid
            ProcessingError: If processing fails
            TimeoutError: If processing exceeds configured timeout

        Example:
            >>> input_data = {"query": "Generate test class", "options": {}}
            >>> context = {"session_id": "123", "history": []}
            >>> result = await agent.process(input_data, context)
            >>> assert result['agent'] == 'ExampleAgent'
        """
        # Implementation
        pass
```

### 🔒 **Security Best Practices**

#### **API Security**

```python
# Security middleware implementation
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials

security = HTTPBearer()

async def verify_token(credentials: HTTPAuthorizationCredentials = Depends(security)):
    """Verify JWT token for API access"""
    try:
        payload = jwt.decode(credentials.credentials, settings.jwt_secret,
                           algorithms=[settings.jwt_algorithm])
        return payload
    except jwt.ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token expired"
        )
    except jwt.JWTError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token"
        )

# Protected endpoint example
@app.post("/api/v1/sessions/{session_id}/query")
async def query_session(
    session_id: str,
    request: QueryRequest,
    user: Dict = Depends(verify_token)
):
    """Protected endpoint with authentication"""
    # Implementation
    pass
```

#### **Input Validation and Sanitization**

```python
from pydantic import BaseModel, validator
from typing import Optional, List

class QueryRequest(BaseModel):
    """Validated request model for queries"""
    query: str
    options: Optional[Dict] = {}
    context: Optional[Dict] = {}

    @validator('query')
    def query_must_not_be_empty(cls, v):
        if not v or not v.strip():
            raise ValueError('Query cannot be empty')
        if len(v) > 10000:  # Prevent abuse
            raise ValueError('Query too long')
        return v.strip()

    @validator('options')
    def validate_options(cls, v):
        allowed_keys = {'include_tests', 'format', 'complexity'}
        if v and not set(v.keys()).issubset(allowed_keys):
            raise ValueError(f'Invalid options. Allowed: {allowed_keys}')
        return v
```

### 📊 **Performance Optimization**

#### **Async Best Practices**

```python
# Efficient async patterns
async def process_multiple_queries(queries: List[str]) -> List[Dict]:
    """Process multiple queries concurrently"""

    # Use semaphore to limit concurrency
    semaphore = asyncio.Semaphore(10)

    async def process_single_query(query: str) -> Dict:
        async with semaphore:
            return await agent.process(query)

    # Process all queries concurrently
    tasks = [process_single_query(query) for query in queries]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Handle any exceptions
    processed_results = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            processed_results.append({
                "error": str(result),
                "query_index": i
            })
        else:
            processed_results.append(result)

    return processed_results
```

#### **Caching Strategies**

```python
from functools import wraps
import redis
import json
import hashlib

class CacheManager:
    def __init__(self):
        self.redis_client = redis.Redis.from_url(settings.redis_url)
        self.default_ttl = 3600  # 1 hour

    def cache_result(self, ttl: int = None):
        """Decorator for caching function results"""
        def decorator(func):
            @wraps(func)
            async def wrapper(*args, **kwargs):
                # Create cache key from function name and arguments
                cache_key = self._create_cache_key(func.__name__, args, kwargs)

                # Try to get cached result
                cached_result = await self._get_cached_result(cache_key)
                if cached_result:
                    return cached_result

                # Execute function and cache result
                result = await func(*args, **kwargs)
                await self._cache_result(cache_key, result, ttl or self.default_ttl)

                return result
            return wrapper
        return decorator

    def _create_cache_key(self, func_name: str, args: tuple, kwargs: dict) -> str:
        """Create deterministic cache key"""
        key_data = {
            "function": func_name,
            "args": args,
            "kwargs": sorted(kwargs.items())
        }
        key_string = json.dumps(key_data, sort_keys=True)
        return hashlib.sha256(key_string.encode()).hexdigest()
```

---

## 🚀 Development Workflow

### 🔄 **Git Workflow**

```bash
# 1. Create feature branch
git checkout -b feature/your-new-agent

# 2. Implement your changes
# - Write code
# - Add tests
# - Update documentation

# 3. Run tests and quality checks
pytest tests/
flake8 src/
black src/ tests/
mypy src/

# 4. Commit changes
git add .
git commit -m "feat: add YourSpecializedAgent for specific functionality

- Implements core processing logic
- Adds comprehensive test coverage
- Updates documentation and configuration"

# 5. Push and create pull request
git push origin feature/your-new-agent
# Create pull request via GitHub UI
```

### 🔍 **Code Review Guidelines**

#### **Review Checklist**

- [ ] **Functionality**: Code works as intended and handles edge cases
- [ ] **Tests**: Comprehensive test coverage including unit and integration tests
- [ ] **Documentation**: All public APIs documented with examples
- [ ] **Performance**: No obvious performance bottlenecks
- [ ] **Security**: Input validation and secure coding practices
- [ ] **Style**: Follows project coding standards
- [ ] **Configuration**: Proper configuration management
- [ ] **Error Handling**: Graceful error handling and logging

#### **Pull Request Template**

```markdown
## Description

Brief description of the changes and their purpose.

## Type of Change

- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation update
- [ ] Performance improvement

## Testing

- [ ] Unit tests added/updated
- [ ] Integration tests added/updated
- [ ] End-to-end tests added/updated
- [ ] Manual testing completed

## Documentation

- [ ] Code documentation updated
- [ ] Wiki documentation updated
- [ ] README updated (if needed)

## Performance Impact

Description of any performance implications.

## Security Considerations

Any security-related changes or considerations.
```

---

## 🐛 Debugging and Troubleshooting

### 🔍 **Debugging Tools**

#### **Enhanced Logging**

```python
import logging
import structlog

# Configure structured logging for debugging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer()
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger()

# Usage in agent development
async def debug_agent_execution(self, input_data: Dict, context: Dict):
    """Debug agent execution with detailed logging"""

    logger.info("Agent execution started",
                agent=self.__class__.__name__,
                input_keys=list(input_data.keys()),
                context_keys=list(context.keys()))

    try:
        result = await self.process(input_data, context)

        logger.info("Agent execution completed successfully",
                   agent=self.__class__.__name__,
                   result_keys=list(result.keys()),
                   processing_time=result.get('metadata', {}).get('processing_time'))

        return result

    except Exception as e:
        logger.error("Agent execution failed",
                    agent=self.__class__.__name__,
                    error=str(e),
                    error_type=type(e).__name__,
                    input_data=input_data,
                    exc_info=True)
        raise
```

#### **Performance Profiling**

```python
import cProfile
import pstats
from contextlib import asynccontextmanager

@asynccontextmanager
async def profile_execution(operation_name: str):
    """Profile async operation execution"""
    profiler = cProfile.Profile()
    profiler.enable()

    start_time = time.time()
    try:
        yield
    finally:
        profiler.disable()
        end_time = time.time()

        # Save profiling results
        profiler.dump_stats(f"profiles/{operation_name}_{int(start_time)}.prof")

        # Print quick stats
        stats = pstats.Stats(profiler)
        stats.sort_stats('cumulative')
        stats.print_stats(10)

        print(f"Operation '{operation_name}' took {end_time - start_time:.2f} seconds")

# Usage
async def debug_agent_performance():
    async with profile_execution("agent_processing"):
        result = await agent.process(input_data, context)
```

### 🐛 **Common Issues and Solutions**

#### **Vector Database Connection Issues**

```python
# Debug Milvus connection
async def debug_milvus_connection():
    """Debug and diagnose Milvus connection issues"""

    try:
        from src.retrievers.milvus_manager import MilvusManager

        manager = MilvusManager()

        # Test basic connection
        logger.info("Testing Milvus connection...")
        health_status = await manager.health_check()
        logger.info(f"Health check result: {health_status}")

        # Test collection access
        for collection_name in manager.collections.values():
            try:
                collection_info = await manager.get_collection_info(collection_name)
                logger.info(f"Collection {collection_name}: {collection_info}")
            except Exception as e:
                logger.error(f"Failed to access collection {collection_name}: {e}")

        # Test query execution
        test_query = "test query"
        try:
            results = await manager.search(
                collection_name="sf_apex_best_practices",
                query_text=test_query,
                limit=5
            )
            logger.info(f"Test query returned {len(results)} results")
        except Exception as e:
            logger.error(f"Test query failed: {e}")

    except Exception as e:
        logger.error(f"Milvus debugging failed: {e}", exc_info=True)
```

#### **Agent Pipeline Debugging**

```python
# Debug agent pipeline execution
async def debug_agent_pipeline(query: str, session_id: str):
    """Debug complete agent pipeline execution"""

    from src.agents.supervisor import SupervisorAgent

    supervisor = SupervisorAgent()

    # Enable debug mode
    supervisor.debug_mode = True

    try:
        # Step 1: Query analysis
        logger.info("Starting query analysis...")
        analysis = await supervisor.analyze_query(query)
        logger.info(f"Query analysis result: {analysis}")

        # Step 2: Pipeline construction
        logger.info("Building execution pipeline...")
        pipeline = await supervisor.build_pipeline(analysis)
        logger.info(f"Pipeline: {[agent.__class__.__name__ for agent in pipeline]}")

        # Step 3: Execute each agent with debugging
        results = []
        for i, agent in enumerate(pipeline):
            logger.info(f"Executing agent {i+1}/{len(pipeline)}: {agent.__class__.__name__}")

            try:
                result = await agent.process(analysis, {})
                results.append(result)
                logger.info(f"Agent {agent.__class__.__name__} completed successfully")
            except Exception as e:
                logger.error(f"Agent {agent.__class__.__name__} failed: {e}")
                raise

        # Step 4: Response synthesis
        logger.info("Synthesizing final response...")
        final_response = await supervisor.synthesize_response(results, analysis)

        return final_response

    except Exception as e:
        logger.error(f"Pipeline debugging failed: {e}", exc_info=True)
        raise
```

---

## 📚 Development Resources

### 🔗 **External Libraries and Tools**

- **[LangChain](https://python.langchain.com/)** - Framework for LLM applications
- **[LangGraph](https://langchain-ai.github.io/langgraph/)** - Graph-based agent orchestration
- **[FastAPI](https://fastapi.tiangolo.com/)** - Modern web framework for APIs
- **[Pydantic](https://pydantic-docs.helpmanual.io/)** - Data validation using Python type annotations
- **[Pytest](https://docs.pytest.org/)** - Testing framework
- **[Milvus](https://milvus.io/)** - Vector database documentation

### 📖 **Internal Documentation**

- **[Agent System Overview](Agent-System-Overview)** - Understanding the agent architecture
- **[Architecture Deep Dive](Architecture-Deep-Dive)** - Technical architecture details
- **[API Documentation](API-Documentation)** - REST API reference
- **[Vector Database Guide](Vector-Database-Guide)** - Milvus setup and management

### 🎯 **Example Projects**

```python
# Example: Simple custom agent implementation
# See: examples/custom_agent_example.py

class DocumentationAgent(BaseAgent):
    """Agent for generating comprehensive documentation"""

    async def process(self, input_data: Dict, context: Dict) -> Dict:
        code = input_data.get("code", "")
        doc_type = input_data.get("type", "general")

        # Generate documentation based on code analysis
        documentation = await self._generate_documentation(code, doc_type)

        return {
            "agent": "DocumentationAgent",
            "documentation": documentation,
            "metadata": {
                "type": doc_type,
                "lines_documented": len(documentation.split('\n'))
            }
        }
```

---

## 🚀 Next Steps

### 🎯 **Ready to Contribute?**

1. **Pick an Issue**: Check our [GitHub Issues](https://github.com/your-org/isc-code-connect-agent/issues) for good first issues
2. **Join Discussions**: Participate in our [GitHub Discussions](https://github.com/your-org/isc-code-connect-agent/discussions)
3. **Follow the Workflow**: Use the development workflow outlined above
4. **Get Help**: Reach out via our [Support channels](Support) if you need assistance

### 📚 **Learn More**

- **[Use Cases and Examples](Use-Cases-and-Examples)** - See practical applications
- **[Security Best Practices](Security-and-Best-Practices)** - Production deployment guidelines
- **[API Documentation](API-Documentation)** - Integrate with the system
- **[FAQ & Troubleshooting](FAQ-and-Troubleshooting)** - Common questions and solutions

---

_Ready to build the future of AI-assisted Salesforce development? Let's code together!_ 🚀✨
