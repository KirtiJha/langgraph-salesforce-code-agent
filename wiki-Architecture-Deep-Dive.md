# 🏗️ Architecture Deep Dive

> **Technical deep dive into ISC-CodeConnect's system architecture, components, and integration patterns**

---

## 🎯 System Overview

ISC-CodeConnect is built as a **modular, scalable multi-agent system** that combines modern AI orchestration with enterprise-grade infrastructure. The architecture is designed for high availability, extensibility, and maintainability in production Salesforce development environments.

### 🧩 Core Architectural Principles

- **Microservices Architecture**: Loosely coupled, independently deployable components
- **Event-Driven Design**: Asynchronous communication between system components
- **Stateless Agents**: Agents maintain no internal state for horizontal scalability
- **Configuration-Driven**: Behavior modification without code changes
- **Cloud-Native**: Optimized for containerized deployment and orchestration

---

## 🏛️ System Architecture Diagram

```mermaid
graph TB
    subgraph "Client Layer"
        WEB[Web Interface]
        API[REST API Client]
        CLI[CLI Tool]
    end

    subgraph "API Gateway Layer"
        GATEWAY[FastAPI Gateway]
        AUTH[Authentication]
        RATE[Rate Limiting]
        LOG[Request Logging]
    end

    subgraph "Orchestration Layer"
        SUPERVISOR[Supervisor Agent]
        ROUTER[Router Agent]
        SESSION[Session Manager]
    end

    subgraph "Agent Layer"
        QUERY[Query Analysis]
        RESEARCH[Research Agent]
        FOLLOWUP[Followup Agent]

        subgraph "Generation Agents"
            TEST[Test Generator]
            LWC[LWC Generator]
            APEX[Apex Generator]
            SPECIAL[Specialized Agents]
        end
    end

    subgraph "Data Layer"
        subgraph "Vector Database (IBM CIO Milvus)"
            MILVUS[(Milvus Collections)]
            COLLECTION1[(Apex Best Practices)]
            COLLECTION2[(Test Patterns)]
            COLLECTION3[(LWC Components)]
            COLLECTION4[(Trigger Patterns)]
            COLLECTION5[(Integration Patterns)]
        end

        subgraph "Configuration"
            CONFIG[(Config Store)]
            SECRETS[(Secret Manager)]
        end
    end

    subgraph "External Services"
        WATSONX[IBM WatsonX.ai]
        GITHUB[GitHub API]
        JIRA[JIRA API]
    end

    subgraph "Infrastructure"
        MONITORING[Monitoring & Logging]
        CACHE[Redis Cache]
        QUEUE[Message Queue]
    end

    %% Connections
    WEB --> GATEWAY
    API --> GATEWAY
    CLI --> GATEWAY

    GATEWAY --> AUTH
    GATEWAY --> RATE
    GATEWAY --> LOG
    GATEWAY --> SUPERVISOR

    SUPERVISOR --> ROUTER
    SUPERVISOR --> SESSION

    ROUTER --> QUERY
    ROUTER --> RESEARCH
    ROUTER --> FOLLOWUP
    ROUTER --> TEST
    ROUTER --> LWC
    ROUTER --> APEX
    ROUTER --> SPECIAL

    RESEARCH --> MILVUS
    TEST --> COLLECTION2
    LWC --> COLLECTION3
    APEX --> COLLECTION1

    SUPERVISOR --> WATSONX
    RESEARCH --> GITHUB
    SUPERVISOR --> JIRA

    SESSION --> CACHE
    SUPERVISOR --> QUEUE

    GATEWAY --> MONITORING

    style SUPERVISOR fill:#ff9800
    style MILVUS fill:#4caf50
    style WATSONX fill:#2196f3
```

---

## 🔧 Component Architecture

### 🌐 **API Gateway Layer**

#### **FastAPI Application**

```python
# api/main.py - Core API structure
from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware

app = FastAPI(
    title="ISC-CodeConnect API",
    description="Multi-Agent RAG Salesforce Code Assistant",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Middleware stack
app.add_middleware(GZipMiddleware, minimum_size=1000)
app.add_middleware(CORSMiddleware, allow_origins=["*"])
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(RateLimitingMiddleware)
```

#### **Authentication & Authorization**

```python
# Security implementation
class SecurityManager:
    def __init__(self):
        self.jwt_secret = os.getenv("JWT_SECRET")
        self.token_expiry = 3600  # 1 hour

    async def verify_token(self, token: str) -> Dict:
        """Verify JWT token and extract user context"""
        try:
            payload = jwt.decode(token, self.jwt_secret, algorithms=["HS256"])
            return payload
        except jwt.ExpiredSignatureError:
            raise HTTPException(status_code=401, detail="Token expired")
```

### 🎛️ **Orchestration Layer**

#### **Supervisor Agent Architecture**

```python
# src/agents/supervisor.py - Core orchestration
class SupervisorAgent:
    def __init__(self):
        self.llm = self._initialize_watsonx_llm()
        self.agent_registry = AgentRegistry()
        self.session_manager = SessionManager()
        self.performance_monitor = PerformanceMonitor()

    async def process_query(self, query: str, session_id: str) -> Dict:
        """Main query processing pipeline"""
        session = await self.session_manager.get_session(session_id)

        # Phase 1: Query Analysis
        analysis = await self._analyze_query(query, session.context)

        # Phase 2: Pipeline Construction
        pipeline = await self._build_pipeline(analysis)

        # Phase 3: Execution
        result = await self._execute_pipeline(pipeline, query, session)

        # Phase 4: Response Synthesis
        response = await self._synthesize_response(result, analysis)

        return response
```

#### **Session Management**

```python
# Session state management
class SessionManager:
    def __init__(self):
        self.redis_client = redis.Redis.from_url(os.getenv("REDIS_URL"))
        self.session_ttl = 3600  # 1 hour

    async def create_session(self, session_id: str) -> Session:
        """Create new session with context initialization"""
        session = Session(
            id=session_id,
            created_at=datetime.utcnow(),
            context=SessionContext(),
            agent_states={}
        )

        await self._store_session(session)
        return session

    async def update_context(self, session_id: str, new_context: Dict):
        """Update session context with new information"""
        session = await self.get_session(session_id)
        session.context.merge(new_context)
        await self._store_session(session)
```

### 🤖 **Agent Layer Architecture**

#### **Agent Base Class**

```python
# src/agents/base_agent.py - Common agent interface
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

class BaseAgent(ABC):
    def __init__(self, agent_config: Dict):
        self.config = agent_config
        self.llm = self._initialize_llm()
        self.performance_tracker = PerformanceTracker()

    @abstractmethod
    async def process(self, input_data: Dict, context: Dict) -> Dict:
        """Process input and return structured output"""
        pass

    async def validate_output(self, output: Dict) -> bool:
        """Validate agent output quality"""
        return True

    def _track_performance(self, operation: str, duration: float):
        """Track agent performance metrics"""
        self.performance_tracker.record(
            agent=self.__class__.__name__,
            operation=operation,
            duration=duration
        )
```

#### **Research Agent Vector Integration**

```python
# src/agents/research.py - Vector database integration
class ResearchAgent(BaseAgent):
    def __init__(self, config: Dict):
        super().__init__(config)
        self.retriever_factory = RetrieverFactory()
        self.milvus_manager = MilvusManager()

    async def gather_context(self, query: str, collection_types: List[str]) -> Dict:
        """Gather relevant context from multiple vector collections"""

        # Parallel retrieval from multiple collections
        retrieval_tasks = []
        for collection_type in collection_types:
            retriever = self.retriever_factory.get_retriever(collection_type)
            task = self._retrieve_documents(retriever, query)
            retrieval_tasks.append(task)

        # Execute retrievals in parallel
        results = await asyncio.gather(*retrieval_tasks)

        # Merge and rank results
        merged_context = self._merge_and_rank_results(results)

        return {
            "documents": merged_context,
            "metadata": {
                "collections_searched": collection_types,
                "total_documents": len(merged_context),
                "relevance_threshold": self.config.get("similarity_threshold", 0.7)
            }
        }
```

### 🗄️ **Data Layer Architecture**

#### **Milvus Vector Database Integration**

```python
# src/retrievers/milvus_manager.py - Connection management
class MilvusManager:
    def __init__(self):
        self.connection_pool = ConnectionPool(
            host=os.getenv("MILVUS_HOST"),
            port=int(os.getenv("MILVUS_PORT", "19530")),
            user=os.getenv("MILVUS_USER"),
            password=os.getenv("MILVUS_PASSWORD"),
            secure=bool(os.getenv("MILVUS_SECURE", "true")),
            pool_size=10,
            max_retries=3
        )

        self.collections = {
            "apex_best_practices": "sf_apex_best_practices",
            "test_patterns": "sf_test_patterns",
            "lwc_components": "sf_lwc_components",
            "trigger_patterns": "sf_trigger_patterns",
            "integration_patterns": "sf_integration_patterns"
        }

    async def get_connection(self) -> MilvusConnection:
        """Get connection from pool with health check"""
        connection = await self.connection_pool.get_connection()

        if not await self._health_check(connection):
            await self.connection_pool.refresh_connection(connection)
            connection = await self.connection_pool.get_connection()

        return connection
```

#### **Collection Schema Management**

```python
# Vector collection schemas
COLLECTION_SCHEMAS = {
    "apex_best_practices": {
        "fields": [
            {"name": "id", "type": "INT64", "is_primary": True},
            {"name": "content", "type": "VARCHAR", "max_length": 65535},
            {"name": "embedding", "type": "FLOAT_VECTOR", "dim": 1536},
            {"name": "metadata", "type": "JSON"},
            {"name": "category", "type": "VARCHAR", "max_length": 100},
            {"name": "complexity_score", "type": "FLOAT"},
            {"name": "last_updated", "type": "INT64"}
        ],
        "index_config": {
            "index_type": "IVF_FLAT",
            "metric_type": "IP",
            "params": {"nlist": 1024}
        }
    }
    # Additional collection schemas...
}
```

---

## 🔄 Data Flow Architecture

### 📊 **Query Processing Flow**

```mermaid
sequenceDiagram
    participant User
    participant API as FastAPI Gateway
    participant Supervisor as Supervisor Agent
    participant Router as Router Agent
    participant Research as Research Agent
    participant Milvus as Vector DB
    participant Generator as Generation Agent
    participant WatsonX as IBM WatsonX.ai

    User->>API: POST /sessions/{id}/query
    API->>Supervisor: process_query(query, context)

    Supervisor->>Router: analyze_and_route(query)
    Router-->>Supervisor: route_plan

    Supervisor->>Research: gather_context(query, collections)
    Research->>Milvus: search_vectors(query_embedding)
    Milvus-->>Research: relevant_documents
    Research-->>Supervisor: contextual_information

    Supervisor->>Generator: generate_code(query, context)
    Generator->>WatsonX: llm_completion(prompt)
    WatsonX-->>Generator: generated_content
    Generator-->>Supervisor: structured_output

    Supervisor->>Supervisor: synthesize_response(outputs)
    Supervisor-->>API: final_response
    API-->>User: JSON response
```

### 🔄 **Streaming Response Flow**

```python
# Streaming implementation
async def stream_response(query: str, session_id: str):
    """Stream agent responses in real-time"""

    async def generate_stream():
        supervisor = SupervisorAgent()

        # Stream initialization
        yield {
            "type": "init",
            "session_id": session_id,
            "timestamp": datetime.utcnow().isoformat()
        }

        # Stream query analysis
        analysis = await supervisor.analyze_query(query)
        yield {
            "type": "analysis",
            "data": analysis,
            "timestamp": datetime.utcnow().isoformat()
        }

        # Stream agent executions
        async for agent_result in supervisor.execute_pipeline_stream(analysis):
            yield {
                "type": "agent_result",
                "agent": agent_result.agent_name,
                "data": agent_result.output,
                "timestamp": datetime.utcnow().isoformat()
            }

        # Stream final response
        final_response = await supervisor.synthesize_response()
        yield {
            "type": "final",
            "data": final_response,
            "timestamp": datetime.utcnow().isoformat()
        }

    return StreamingResponse(
        generate_stream(),
        media_type="application/x-ndjson"
    )
```

---

## 🔌 Integration Architecture

### 🐙 **GitHub Integration via MCP**

```python
# GitHub MCP Server integration
class GitHubMCPIntegration:
    def __init__(self):
        self.mcp_client = MCPClient("github")
        self.github_tools = [
            "list_repositories",
            "get_file_contents",
            "create_pull_request",
            "search_code",
            "analyze_repository"
        ]

    async def analyze_repository(self, repo_url: str) -> Dict:
        """Analyze repository structure and extract context"""
        analysis = await self.mcp_client.call_tool(
            "analyze_repository",
            {"repository_url": repo_url}
        )

        return {
            "structure": analysis.get("file_structure", {}),
            "patterns": analysis.get("code_patterns", []),
            "dependencies": analysis.get("dependencies", []),
            "salesforce_artifacts": analysis.get("sf_components", [])
        }
```

### 🔧 **JIRA Integration**

```python
# JIRA workflow integration
class JIRAIntegration:
    def __init__(self):
        self.jira_client = JIRA(
            server=os.getenv("JIRA_SERVER"),
            basic_auth=(
                os.getenv("JIRA_USERNAME"),
                os.getenv("JIRA_API_TOKEN")
            )
        )

    async def create_development_task(self, code_request: Dict) -> str:
        """Automatically create JIRA task for code generation request"""

        issue_dict = {
            'project': {'key': 'DEV'},
            'summary': f"Code Generation: {code_request['summary']}",
            'description': self._format_description(code_request),
            'issuetype': {'name': 'Task'},
            'components': [{'name': 'Salesforce Development'}],
            'labels': ['ai-generated', 'code-assistance']
        }

        new_issue = self.jira_client.create_issue(fields=issue_dict)
        return new_issue.key
```

---

## 🚀 Deployment Architecture

### 🐳 **Containerization Strategy**

```dockerfile
# Multi-stage Docker build
FROM python:3.12-slim as base

# Production dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

FROM base as development
# Development dependencies
COPY requirements-dev.txt .
RUN pip install --no-cache-dir -r requirements-dev.txt

FROM base as production
# Application code
COPY src/ /app/src/
COPY api/ /app/api/
COPY config/ /app/config/

WORKDIR /app

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

### ☸️ **Kubernetes Deployment**

```yaml
# kubernetes/deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: isc-codeconnect
  labels:
    app: isc-codeconnect
spec:
  replicas: 3
  selector:
    matchLabels:
      app: isc-codeconnect
  template:
    metadata:
      labels:
        app: isc-codeconnect
    spec:
      containers:
        - name: api
          image: isc-codeconnect:latest
          ports:
            - containerPort: 8000
          env:
            - name: WATSONX_API_KEY
              valueFrom:
                secretKeyRef:
                  name: watsonx-credentials
                  key: api-key
            - name: MILVUS_HOST
              value: "milvus-service"
          resources:
            requests:
              memory: "2Gi"
              cpu: "1000m"
            limits:
              memory: "4Gi"
              cpu: "2000m"
          livenessProbe:
            httpGet:
              path: /health
              port: 8000
            initialDelaySeconds: 30
            periodSeconds: 10
          readinessProbe:
            httpGet:
              path: /ready
              port: 8000
            initialDelaySeconds: 5
            periodSeconds: 5
```

---

## 📊 Monitoring & Observability

### 📈 **Performance Monitoring**

```python
# Monitoring implementation
class PerformanceMonitor:
    def __init__(self):
        self.metrics_collector = PrometheusMetrics()
        self.distributed_tracer = JaegerTracer()

    async def track_agent_execution(self, agent_name: str, operation: str):
        """Track agent execution with distributed tracing"""

        with self.distributed_tracer.start_span(f"{agent_name}.{operation}") as span:
            start_time = time.time()

            try:
                # Agent execution happens here
                yield

                # Success metrics
                execution_time = time.time() - start_time
                self.metrics_collector.record_success(
                    agent=agent_name,
                    operation=operation,
                    duration=execution_time
                )

                span.set_tag("success", True)
                span.set_tag("duration", execution_time)

            except Exception as e:
                # Error metrics
                self.metrics_collector.record_error(
                    agent=agent_name,
                    operation=operation,
                    error_type=type(e).__name__
                )

                span.set_tag("success", False)
                span.set_tag("error", str(e))
                raise
```

### 🔍 **Logging Strategy**

```python
# Structured logging configuration
LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "detailed": {
            "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s (%(filename)s:%(lineno)d)",
            "datefmt": "%Y-%m-%d %H:%M:%S"
        },
        "json": {
            "()": "pythonjsonlogger.jsonlogger.JsonFormatter",
            "format": "%(asctime)s %(name)s %(levelname)s %(message)s"
        }
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "level": "INFO",
            "formatter": "detailed",
            "stream": "ext://sys.stdout"
        },
        "file": {
            "class": "logging.handlers.RotatingFileHandler",
            "level": "DEBUG",
            "formatter": "json",
            "filename": "logs/application.log",
            "maxBytes": 10485760,  # 10MB
            "backupCount": 5
        }
    },
    "loggers": {
        "isc_codeconnect": {
            "level": "DEBUG",
            "handlers": ["console", "file"],
            "propagate": False
        }
    }
}
```

---

## 🔧 Configuration Management

### ⚙️ **Environment-Based Configuration**

```python
# src/config/settings.py - Configuration management
from pydantic import BaseSettings
from typing import Optional, List

class Settings(BaseSettings):
    # Application Settings
    app_name: str = "ISC-CodeConnect"
    app_version: str = "2.0.0"
    debug: bool = False

    # API Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4

    # WatsonX.ai Configuration
    watsonx_project_id: str
    watsonx_api_key: str
    watsonx_url: str = "https://us-south.ml.cloud.ibm.com"

    # Milvus Configuration
    milvus_host: str
    milvus_port: int = 19530
    milvus_user: str
    milvus_password: str
    milvus_secure: bool = True

    # Agent Configuration
    agent_timeout: int = 300
    max_concurrent_agents: int = 3
    similarity_threshold: float = 0.7

    # Caching Configuration
    redis_url: Optional[str] = None
    cache_ttl: int = 3600

    # Security Configuration
    jwt_secret: str
    jwt_algorithm: str = "HS256"
    jwt_expiration: int = 3600

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"

# Global settings instance
settings = Settings()
```

---

## 🔗 Next Steps

### 🛠️ **Development Deep Dive**

Ready to start developing with the system? Check out our **[Development Guide](Development-Guide)** for setup instructions and contribution guidelines.

### 📡 **API Integration**

Need to integrate with the ISC-CodeConnect API? Explore our **[API Documentation](API-Documentation)** for complete endpoint references and examples.

### 🗄️ **Vector Database Setup**

Want to understand the vector database configuration? Review our **[Vector Database Guide](Vector-Database-Guide)** for Milvus setup and optimization.

### 🎯 **Practical Examples**

See the architecture in action with our **[Use Cases and Examples](Use-Cases-and-Examples)** guide.

---

_This architecture is designed for scalability, reliability, and extensibility. Each component can be independently deployed, monitored, and scaled based on your specific needs._ 🏗️✨
