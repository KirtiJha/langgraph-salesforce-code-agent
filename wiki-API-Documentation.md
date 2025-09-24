# 📡 API Documentation

> **Complete REST API reference for ISC-CodeConnect**

---

## 🎯 API Overview

ISC-CodeConnect provides a comprehensive REST API built with **FastAPI** that enables programmatic access to the multi-agent system. The API is designed for integration with development tools, CI/CD pipelines, and custom applications.

### 🌟 **Key Features**

- **RESTful Design**: Standard HTTP methods and status codes
- **Session Management**: Stateful conversations with context preservation
- **Streaming Responses**: Real-time agent execution updates
- **Authentication**: JWT-based security with role-based access
- **Rate Limiting**: Built-in protection against abuse
- **OpenAPI Documentation**: Interactive docs at `/docs` and `/redoc`

### 🔗 **Base URL**

```
Production: https://api.isc-codeconnect.ibm.com
Development: http://localhost:8000
```

---

## 🔐 Authentication

### **JWT Token Authentication**

All API endpoints require authentication via JWT tokens in the Authorization header.

#### **Token Request**

```http
POST /auth/token
Content-Type: application/json

{
  "username": "your_username",
  "password": "your_password"
}
```

#### **Response**

```json
{
  "access_token": "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...",
  "token_type": "bearer",
  "expires_in": 3600,
  "refresh_token": "def50200..."
}
```

#### **Using the Token**

```http
Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9...
```

---

## 🏥 Health & Status

### **Health Check**

Check API health and system status.

```http
GET /health
```

#### **Response**

```json
{
  "status": "healthy",
  "timestamp": "2024-01-15T10:30:00Z",
  "version": "2.0.0",
  "services": {
    "watsonx": "connected",
    "milvus": "connected",
    "redis": "connected"
  },
  "agent_status": {
    "supervisor": "ready",
    "research": "ready",
    "generation": "ready"
  }
}
```

### **Readiness Check**

Check if API is ready to handle requests.

```http
GET /ready
```

#### **Response**

```json
{
  "ready": true,
  "checks": {
    "database": "pass",
    "agents": "pass",
    "external_services": "pass"
  }
}
```

---

## 💬 Session Management

### **Create Session**

Create a new conversation session for stateful interactions.

```http
POST /api/v1/sessions
Content-Type: application/json
Authorization: Bearer {token}

{
  "session_id": "my-dev-session",
  "metadata": {
    "user_id": "developer123",
    "context": "salesforce_development",
    "preferences": {
      "include_tests": true,
      "code_style": "enterprise"
    }
  }
}
```

#### **Response**

```json
{
  "session_id": "my-dev-session",
  "created_at": "2024-01-15T10:30:00Z",
  "expires_at": "2024-01-15T13:30:00Z",
  "status": "active",
  "context": {
    "conversation_count": 0,
    "last_activity": "2024-01-15T10:30:00Z"
  }
}
```

### **Get Session**

Retrieve session information and context.

```http
GET /api/v1/sessions/{session_id}
Authorization: Bearer {token}
```

#### **Response**

```json
{
  "session_id": "my-dev-session",
  "created_at": "2024-01-15T10:30:00Z",
  "last_activity": "2024-01-15T10:45:00Z",
  "message_count": 3,
  "context": {
    "recent_topics": ["apex_testing", "lwc_components"],
    "generated_artifacts": 2,
    "user_preferences": {
      "include_tests": true,
      "code_style": "enterprise"
    }
  },
  "conversation_history": [
    {
      "timestamp": "2024-01-15T10:31:00Z",
      "type": "query",
      "content": "Generate a test class for Account",
      "response_id": "resp_123"
    }
  ]
}
```

### **Delete Session**

End a session and clean up resources.

```http
DELETE /api/v1/sessions/{session_id}
Authorization: Bearer {token}
```

#### **Response**

```json
{
  "session_id": "my-dev-session",
  "status": "deleted",
  "deleted_at": "2024-01-15T11:00:00Z"
}
```

---

## 🤖 Query Processing

### **Submit Query**

Send a query to the multi-agent system for processing.

```http
POST /api/v1/sessions/{session_id}/query
Content-Type: application/json
Authorization: Bearer {token}

{
  "query": "Generate an Apex class for Contact validation with comprehensive test methods",
  "options": {
    "include_tests": true,
    "include_documentation": true,
    "complexity_level": "enterprise",
    "follow_best_practices": true
  },
  "context": {
    "file_type": "apex_class",
    "target_org": "production",
    "related_objects": ["Contact", "Account"]
  }
}
```

#### **Response**

```json
{
  "response_id": "resp_456",
  "session_id": "my-dev-session",
  "timestamp": "2024-01-15T10:32:00Z",
  "status": "completed",
  "processing_time": 8.5,
  "agents_used": [
    "SupervisorAgent",
    "QueryAnalysisAgent",
    "ResearchAgent",
    "ApexGenerationAgent",
    "TestGenerationAgent"
  ],
  "result": {
    "generated_code": "public class ContactValidator {\n    // Implementation...\n}",
    "test_methods": [
      {
        "method_name": "testValidContactCreation",
        "code": "@isTest\npublic static void testValidContactCreation() {\n    // Test implementation...\n}"
      }
    ],
    "documentation": "# ContactValidator Class\n\nThis class provides...",
    "metadata": {
      "confidence_score": 0.92,
      "lines_of_code": 45,
      "test_coverage": 95,
      "best_practices_score": 0.88
    }
  },
  "context_used": {
    "retrieved_documents": 12,
    "collections_searched": ["apex_best_practices", "test_patterns"],
    "relevance_score": 0.85
  }
}
```

### **Stream Query Processing**

Get real-time updates during query processing.

```http
GET /api/v1/sessions/{session_id}/query/{query_id}/stream
Authorization: Bearer {token}
Accept: text/event-stream
```

#### **Server-Sent Events Response**

```
event: init
data: {"session_id": "my-dev-session", "query_id": "query_789", "timestamp": "2024-01-15T10:33:00Z"}

event: analysis
data: {"type": "query_analysis", "result": {"intent": "code_generation", "complexity": 0.7}}

event: agent_start
data: {"agent": "ResearchAgent", "status": "started", "timestamp": "2024-01-15T10:33:05Z"}

event: agent_complete
data: {"agent": "ResearchAgent", "status": "completed", "documents_found": 8, "timestamp": "2024-01-15T10:33:10Z"}

event: agent_start
data: {"agent": "ApexGenerationAgent", "status": "started", "timestamp": "2024-01-15T10:33:11Z"}

event: generation_progress
data: {"progress": 0.4, "current_step": "generating_class_structure"}

event: agent_complete
data: {"agent": "ApexGenerationAgent", "status": "completed", "lines_generated": 45, "timestamp": "2024-01-15T10:33:25Z"}

event: final_result
data: {"status": "completed", "response_id": "resp_456", "processing_time": 25.3}
```

---

## 🔍 Context & Retrieval

### **Search Knowledge Base**

Search across vector database collections for relevant context.

```http
POST /api/v1/search
Content-Type: application/json
Authorization: Bearer {token}

{
  "query": "Apex trigger best practices for bulk operations",
  "collections": ["apex_best_practices", "trigger_patterns"],
  "limit": 10,
  "similarity_threshold": 0.7,
  "include_metadata": true
}
```

#### **Response**

```json
{
  "query": "Apex trigger best practices for bulk operations",
  "total_results": 8,
  "processing_time": 0.45,
  "collections_searched": ["apex_best_practices", "trigger_patterns"],
  "results": [
    {
      "content": "When implementing Apex triggers for bulk operations, always use collections (List, Set, Map) to handle multiple records efficiently...",
      "metadata": {
        "source": "salesforce_best_practices.md",
        "category": "trigger_optimization",
        "last_updated": "2024-01-10T00:00:00Z",
        "tags": ["bulk", "performance", "triggers"]
      },
      "score": 0.92,
      "collection": "apex_best_practices"
    }
  ]
}
```

### **Get Available Collections**

List all available vector database collections.

```http
GET /api/v1/collections
Authorization: Bearer {token}
```

#### **Response**

```json
{
  "collections": [
    {
      "name": "apex_best_practices",
      "description": "Apex coding standards and optimization patterns",
      "document_count": 1247,
      "last_updated": "2024-01-14T08:00:00Z",
      "categories": ["patterns", "performance", "security"]
    },
    {
      "name": "test_patterns",
      "description": "Test class templates and methodologies",
      "document_count": 892,
      "last_updated": "2024-01-13T15:30:00Z",
      "categories": ["unit_testing", "mock_objects", "data_factory"]
    },
    {
      "name": "lwc_components",
      "description": "Lightning Web Component architectures and examples",
      "document_count": 634,
      "last_updated": "2024-01-12T12:00:00Z",
      "categories": ["components", "events", "styling"]
    }
  ]
}
```

---

## 🎯 Specialized Endpoints

### **Code Generation**

Direct code generation without full conversation context.

```http
POST /api/v1/generate/code
Content-Type: application/json
Authorization: Bearer {token}

{
  "type": "apex_class",
  "requirements": {
    "class_name": "OpportunityProcessor",
    "functionality": "Process opportunity records with validation and notifications",
    "objects": ["Opportunity", "Account", "Contact"],
    "include_tests": true,
    "bulk_processing": true
  },
  "options": {
    "code_style": "enterprise",
    "include_comments": true,
    "optimize_for_performance": true
  }
}
```

#### **Response**

```json
{
  "generation_id": "gen_789",
  "type": "apex_class",
  "timestamp": "2024-01-15T10:35:00Z",
  "generated_artifacts": {
    "main_class": {
      "filename": "OpportunityProcessor.cls",
      "code": "public class OpportunityProcessor {\n    // Class implementation...\n}",
      "lines_of_code": 120,
      "complexity_score": 0.6
    },
    "test_class": {
      "filename": "OpportunityProcessorTest.cls",
      "code": "@isTest\npublic class OpportunityProcessorTest {\n    // Test implementation...\n}",
      "test_methods": 8,
      "estimated_coverage": 95
    }
  },
  "metadata": {
    "confidence_score": 0.89,
    "best_practices_compliance": 0.92,
    "security_score": 0.88,
    "performance_score": 0.85
  }
}
```

### **Test Generation**

Generate test methods for existing code.

```http
POST /api/v1/generate/tests
Content-Type: application/json
Authorization: Bearer {token}

{
  "source_code": "public class AccountController {\n    public static List<Account> getAccounts() {\n        return [SELECT Id, Name FROM Account LIMIT 10];\n    }\n}",
  "test_requirements": {
    "coverage_target": 90,
    "include_negative_tests": true,
    "mock_external_calls": true,
    "include_bulk_tests": true
  },
  "context": {
    "sobjects_used": ["Account"],
    "permissions_required": ["read_accounts"]
  }
}
```

#### **Response**

```json
{
  "generation_id": "test_123",
  "source_class": "AccountController",
  "timestamp": "2024-01-15T10:36:00Z",
  "test_class": {
    "filename": "AccountControllerTest.cls",
    "code": "@isTest\npublic class AccountControllerTest {\n    @testSetup\n    static void setupTestData() {\n        // Test data setup...\n    }\n    \n    @isTest\n    static void testGetAccountsPositive() {\n        // Positive test...\n    }\n    \n    @isTest\n    static void testGetAccountsNoRecords() {\n        // Negative test...\n    }\n}",
    "test_methods": [
      {
        "name": "testGetAccountsPositive",
        "type": "positive",
        "description": "Tests successful retrieval of account records"
      },
      {
        "name": "testGetAccountsNoRecords",
        "type": "negative",
        "description": "Tests behavior when no accounts exist"
      }
    ]
  },
  "coverage_analysis": {
    "estimated_coverage": 92,
    "covered_methods": ["getAccounts"],
    "test_scenarios": 3
  }
}
```

### **LWC Generation**

Generate Lightning Web Components with complete structure.

```http
POST /api/v1/generate/lwc
Content-Type: application/json
Authorization: Bearer {token}

{
  "component_name": "contactManager",
  "requirements": {
    "functionality": "Display and edit contact records with real-time validation",
    "data_source": "Contact",
    "features": ["search", "edit", "create", "delete"],
    "ui_framework": "slds"
  },
  "options": {
    "responsive_design": true,
    "accessibility_compliant": true,
    "include_tests": true,
    "include_documentation": true
  }
}
```

#### **Response**

```json
{
  "generation_id": "lwc_456",
  "component_name": "contactManager",
  "timestamp": "2024-01-15T10:37:00Z",
  "component_files": {
    "html": {
      "filename": "contactManager.html",
      "code": "<template>\n    <lightning-card title=\"Contact Manager\">\n        <!-- Component template -->\n    </lightning-card>\n</template>"
    },
    "javascript": {
      "filename": "contactManager.js",
      "code": "import { LightningElement, track, wire } from 'lwc';\n// Component logic..."
    },
    "css": {
      "filename": "contactManager.css",
      "code": ".contact-manager {\n    /* Component styles */\n}"
    },
    "metadata": {
      "filename": "contactManager.js-meta.xml",
      "code": "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<LightningComponentBundle xmlns=\"http://soap.sforce.com/2006/04/metadata\">\n    <!-- Metadata configuration -->\n</LightningComponentBundle>"
    },
    "test": {
      "filename": "__tests__/contactManager.test.js",
      "code": "import { createElement } from 'lwc';\nimport ContactManager from 'c/contactManager';\n// Jest tests..."
    }
  },
  "metadata": {
    "accessibility_score": 0.95,
    "performance_score": 0.88,
    "slds_compliance": true,
    "responsive_features": ["mobile", "tablet", "desktop"]
  }
}
```

---

## 📊 Analytics & Monitoring

### **Query Analytics**

Get analytics data for session queries and performance.

```http
GET /api/v1/analytics/queries
Authorization: Bearer {token}
Query Parameters:
  - start_date: 2024-01-01T00:00:00Z
  - end_date: 2024-01-15T23:59:59Z
  - session_id: optional
  - user_id: optional
```

#### **Response**

```json
{
  "period": {
    "start": "2024-01-01T00:00:00Z",
    "end": "2024-01-15T23:59:59Z"
  },
  "summary": {
    "total_queries": 1247,
    "successful_queries": 1198,
    "failed_queries": 49,
    "average_response_time": 6.8,
    "total_processing_time": 8476.3
  },
  "query_types": {
    "code_generation": 687,
    "test_generation": 324,
    "lwc_generation": 156,
    "analysis": 80
  },
  "agent_performance": {
    "SupervisorAgent": {
      "executions": 1247,
      "average_time": 0.8,
      "success_rate": 0.99
    },
    "ResearchAgent": {
      "executions": 1198,
      "average_time": 2.1,
      "success_rate": 0.97
    }
  }
}
```

### **System Metrics**

Get system performance and health metrics.

```http
GET /api/v1/metrics
Authorization: Bearer {token}
```

#### **Response**

```json
{
  "timestamp": "2024-01-15T10:40:00Z",
  "system": {
    "uptime_seconds": 86400,
    "memory_usage": {
      "used_mb": 2048,
      "available_mb": 6144,
      "usage_percent": 33.3
    },
    "cpu_usage_percent": 25.6
  },
  "api": {
    "requests_per_minute": 45,
    "active_sessions": 23,
    "queue_depth": 5
  },
  "services": {
    "watsonx": {
      "status": "healthy",
      "response_time_ms": 234,
      "requests_last_hour": 892
    },
    "milvus": {
      "status": "healthy",
      "connection_pool_active": 8,
      "queries_last_hour": 445
    },
    "redis": {
      "status": "healthy",
      "memory_usage_mb": 156,
      "connected_clients": 12
    }
  }
}
```

---

## 🛠️ Admin Endpoints

### **Agent Management**

Control agent status and configuration.

```http
GET /api/v1/admin/agents
Authorization: Bearer {admin_token}
```

#### **Response**

```json
{
  "agents": [
    {
      "name": "SupervisorAgent",
      "status": "active",
      "instances": 3,
      "configuration": {
        "model": "ibm/granite-13b-chat-v2",
        "temperature": 0.1,
        "max_iterations": 10
      },
      "performance": {
        "average_response_time": 0.8,
        "success_rate": 0.99,
        "error_rate": 0.01
      }
    }
  ]
}
```

### **Configuration Management**

Update system configuration dynamically.

```http
PUT /api/v1/admin/config
Content-Type: application/json
Authorization: Bearer {admin_token}

{
  "agent_timeouts": {
    "default": 30,
    "research_agent": 45,
    "generation_agents": 60
  },
  "rate_limits": {
    "queries_per_minute": 100,
    "sessions_per_user": 10
  },
  "feature_flags": {
    "streaming_responses": true,
    "batch_processing": true,
    "experimental_agents": false
  }
}
```

---

## 🔧 SDK Examples

### **Python SDK**

```python
from isc_codeconnect import ISCClient

# Initialize client
client = ISCClient(
    base_url="https://api.isc-codeconnect.ibm.com",
    api_key="your_api_key"
)

# Create session
session = await client.create_session("my-session")

# Submit query
response = await client.query(
    session_id="my-session",
    query="Generate an Apex class for lead conversion",
    options={
        "include_tests": True,
        "complexity_level": "enterprise"
    }
)

# Stream query processing
async for update in client.stream_query(session_id, query):
    print(f"Agent: {update.agent}, Status: {update.status}")
```

### **JavaScript SDK**

```javascript
import { ISCClient } from "@isc/codeconnect-sdk";

// Initialize client
const client = new ISCClient({
  baseUrl: "https://api.isc-codeconnect.ibm.com",
  apiKey: "your_api_key",
});

// Create session and submit query
const session = await client.createSession("my-session");
const response = await client.query({
  sessionId: "my-session",
  query: "Generate a Lightning Web Component for data visualization",
  options: {
    includeTests: true,
    responsive: true,
  },
});

console.log("Generated component:", response.result.component_files);
```

### **cURL Examples**

```bash
# Create session
curl -X POST "https://api.isc-codeconnect.ibm.com/api/v1/sessions" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"session_id": "cli-session"}'

# Submit query
curl -X POST "https://api.isc-codeconnect.ibm.com/api/v1/sessions/cli-session/query" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Create a test class for OpportunityTrigger",
    "options": {"include_negative_tests": true}
  }'

# Stream processing
curl -N "https://api.isc-codeconnect.ibm.com/api/v1/sessions/cli-session/query/query_123/stream" \
  -H "Authorization: Bearer $TOKEN" \
  -H "Accept: text/event-stream"
```

---

## ⚠️ Error Handling

### **HTTP Status Codes**

- **200 OK**: Request successful
- **201 Created**: Resource created successfully
- **400 Bad Request**: Invalid request format or parameters
- **401 Unauthorized**: Authentication required or failed
- **403 Forbidden**: Insufficient permissions
- **404 Not Found**: Resource not found
- **422 Unprocessable Entity**: Validation errors
- **429 Too Many Requests**: Rate limit exceeded
- **500 Internal Server Error**: Server error
- **503 Service Unavailable**: Service temporarily unavailable

### **Error Response Format**

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "Request validation failed",
    "details": {
      "field": "query",
      "issue": "Query cannot be empty",
      "provided_value": ""
    },
    "request_id": "req_789",
    "timestamp": "2024-01-15T10:45:00Z"
  }
}
```

### **Common Error Codes**

- `AUTHENTICATION_FAILED`: Invalid or expired token
- `VALIDATION_ERROR`: Request validation failed
- `SESSION_NOT_FOUND`: Session does not exist
- `AGENT_TIMEOUT`: Agent processing timeout
- `RATE_LIMIT_EXCEEDED`: Too many requests
- `SERVICE_UNAVAILABLE`: External service unavailable
- `QUOTA_EXCEEDED`: Usage quota exceeded

---

## 📚 Next Steps

### 🚀 **Get Started**

Ready to integrate with ISC-CodeConnect? Start with our **[Getting Started](Getting-Started)** guide for setup instructions.

### 🤖 **Understand the System**

Learn about the underlying architecture in our **[Agent System Overview](Agent-System-Overview)** and **[Architecture Deep Dive](Architecture-Deep-Dive)**.

### 🎯 **See It in Action**

Explore practical examples and use cases in our **[Use Cases and Examples](Use-Cases-and-Examples)** guide.

### 🔧 **Development**

Want to extend or modify the API? Check our **[Development Guide](Development-Guide)** for contributor guidelines.

---

_The ISC-CodeConnect API is designed to be developer-friendly and production-ready. Start building intelligent Salesforce development tools today!_ 📡✨
