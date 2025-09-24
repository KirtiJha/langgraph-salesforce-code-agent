# System Overview

## Architecture Introduction

ISC-CodeConnect is a sophisticated multi-agent RAG system designed specifically for Salesforce development. The system orchestrates 14 specialized AI agents to provide intelligent code analysis, generation, and testing support.

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Frontend (Next.js)                      │
│                    IBM Carbon Design System                    │
└─────────────────────┬───────────────────────────────────────────┘
                      │ REST API / WebSocket
┌─────────────────────▼───────────────────────────────────────────┐
│                    API Gateway Layer                           │
│                   Authentication & Rate Limiting               │
└─────────────────────┬───────────────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────────────┐
│                  Supervisor Agent                              │
│              Query Decomposition & Orchestration               │
└─────────────────────┬───────────────────────────────────────────┘
                      │
┌─────────────────────▼───────────────────────────────────────────┐
│                    Router Agent                                │
│              Query Analysis & Agent Selection                  │
└─┬─────────────────┬─────────────────┬─────────────────────────┬─┘
  │                 │                 │                         │
  ▼                 ▼                 ▼                         ▼
┌─────────┐    ┌─────────┐    ┌─────────────┐         ┌─────────────┐
│ Apex    │    │ LWC     │    │ Test        │         │ General     │
│ Agents  │    │ Agents  │    │ Generation  │         │ Query       │
│         │    │         │    │ Pipeline    │         │ Processor   │
└─────────┘    └─────────┘    └─────────────┘         └─────────────┘
```

## Core Components

### 1. Multi-Agent Orchestration

- **LangGraph Framework**: Manages agent coordination and workflow
- **14 Specialized Agents**: Each with specific domain expertise
- **Dynamic Routing**: Intelligent query distribution based on intent analysis

### 2. Knowledge Base Infrastructure

- **Milvus Vector Database**: High-performance vector storage and retrieval
- **5 Specialized Collections**: Organized by code type and purpose
- **Parallel Retrieval**: Simultaneous context queries for optimal performance

### 3. Memory Management

- **Session Memory**: LangGraph Checkpointer for conversation state
- **Persistent Memory**: MongoDB for long-term chat history
- **Context Memory**: Retrieved code snippets and analysis results

### 4. IBM WatsonX.ai Integration

- **Granite Models**: IBM's foundation models for code understanding
- **Optimized Prompts**: Specialized prompts for each agent type
- **Error Handling**: Robust fallback mechanisms

## Data Flow Architecture

### Query Processing Flow

1. **User Query** → Frontend Interface
2. **API Gateway** → Authentication & Validation
3. **Supervisor Agent** → Query Decomposition
4. **Router Agent** → Agent Selection
5. **Context Analyzer** → Retrieval Context Preparation
6. **Retriever Agent** → Parallel Vector Search
7. **Research Agent** → Detailed Analysis & Roadmap
8. **Specialized Agent** → Final Response Generation

### Memory Flow

```
Session Memory (LangGraph) ←→ Agent Execution Context
        ↓
Persistent Memory (MongoDB) ←→ Chat History Storage
        ↓
Context Memory ←→ Retrieved Code Snippets
```

## Vector Database Schema

### Collections Overview

| Collection       | Purpose               | Content Type       | Vector Dimension |
| ---------------- | --------------------- | ------------------ | ---------------- |
| `apex_code`      | Apex classes/triggers | Source code chunks | 768              |
| `apex_test_code` | Test patterns         | Test class chunks  | 768              |
| `lwc_html_code`  | UI templates          | HTML/XML chunks    | 768              |
| `lwc_js_code`    | Component logic       | JavaScript chunks  | 768              |
| `lwc_test_code`  | Frontend tests        | Jest test chunks   | 768              |

### Source Repositories

- **PRM**: Process Management Repository
- **Global-Schema**: Global schema definitions
- **Global-Core**: Core framework components
- **Sales**: Sales-specific implementations
- **Sirion-Schema**: Sirion schema definitions

## Agent Specialization Matrix

| Agent Type       | Primary Function       | Secondary Functions                    |
| ---------------- | ---------------------- | -------------------------------------- |
| Supervisor       | Query orchestration    | Stage management, error handling       |
| Router           | Query classification   | Intent analysis, agent selection       |
| Context Analyzer | Retrieval optimization | Query enhancement, context preparation |
| Retriever        | Vector search          | Parallel retrieval, relevance scoring  |
| Research         | Analysis & planning    | Fact grounding, roadmap creation       |
| Code Generators  | Code creation          | Pattern matching, best practices       |
| Test Generators  | Test creation          | Coverage analysis, mock generation     |

## Performance Characteristics

### Scalability

- **Horizontal Scaling**: Independent agent scaling
- **Parallel Processing**: Concurrent retrieval and generation
- **Load Distribution**: Dynamic agent allocation

### Reliability

- **Error Recovery**: Graceful fallback mechanisms
- **Circuit Breakers**: Prevent cascade failures
- **Health Monitoring**: Real-time system health checks

### Security

- **API Key Management**: Secure credential storage
- **Input Validation**: Query sanitization
- **Access Control**: Role-based permissions
- **Audit Logging**: Comprehensive activity tracking

## Technology Stack Integration

### Backend Stack

```
Python 3.12+ Runtime
├── LangGraph (Agent Orchestration)
├── LangChain (LLM Framework)
├── IBM WatsonX.ai (Model Inference)
├── Milvus (Vector Database)
├── MongoDB (Persistent Storage)
└── FastAPI (REST API Framework)
```
