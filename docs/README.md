# ISC-CodeConnect Documentation

Welcome to the ISC-CodeConnect documentation. This comprehensive guide will help you understand, use, and contribute to the multi-agent RAG Salesforce code assistant.

## 🎯 System Overview

ISC-CodeConnect is an advanced AI-powered code assistant specifically designed for Salesforce development. It features:

- **🤖 Multi-Agent Architecture**: Specialized agents working in orchestrated pipelines
- **🗄️ IBM CIO Milvus Integration**: Production-grade vector database with connection pooling
- **⚡ Intelligent Code Generation**: Apex classes, test methods, and Lightning Web Components
- **🔍 Context-Aware Retrieval**: Sophisticated code search across 5 specialized collections
- **🔄 Session-Based API**: FastAPI with streaming responses and state management
- **📊 Advanced Analytics**: Query optimization and performance monitoring

## 📋 Documentation Structure

### 🏗️ [Architecture](./architecture/)

- [System Overview](./architecture/system-overview.md) - High-level system architecture and data flow

### 🤖 [Agents](./agents/)

- [Agent Overview](./agents/overview.md) - Complete guide to all agent types and interactions
- **Core Orchestration Agents:**
  - [Supervisor Agent](./agents/supervisor.md) - Query decomposition and stage orchestration
  - [Router Agent](./agents/router.md) - Query analysis and agent selection
  - [Follow-up Handler](./agents/followup.md) - Multi-turn conversation enhancement
  - [Query Analysis Agent](./agents/query-analysis.md) - Query intent analysis and classification
  - [Research Agent](./agents/research.md) - Detailed analysis and planning
- **Generation Pipelines:**
  - [Test Generation Pipeline](./agents/test-generation.md) - 5-stage Apex test generation workflow
  - [LWC Generation Pipeline](./agents/lwc-generation.md) - 4-stage Lightning Web Component generation
- **Support Agents:**
  - [Specialized Agents](./agents/specialized-agents.md) - Context analyzers, error handlers, and system support

### 🔧 [API Reference](./api/)

- [REST API Endpoints](./api/endpoints.md) - FastAPI endpoints with session-based authentication

### 👤 [User Guide](./user-guide/)

- [Getting Started](./user-guide/getting-started.md) - Quick start guide for new users

### 💻 [Development](./development/)

- [Development Setup](./development/setup.md) - Local development environment configuration

### ️ [Vector Database](./vector-db/)

- [Milvus Setup](./vector-db/milvus-setup.md) - IBM CIO hosted Milvus configuration and local development
- [Milvus Connection Manager](./vector-db/milvus_manager.md) - Connection pooling and health monitoring
- [Retriever Factory](./vector-db/retriever-factory.md) - Vector database abstraction and specialized retrievers

## 🚀 Quick Navigation

### For New Users

1. Start with [Getting Started](./user-guide/getting-started.md)
2. Review [System Overview](./architecture/system-overview.md)
3. Follow [Development Setup](./development/setup.md)

### For Developers

1. Understand [Agent Overview](./agents/overview.md) and [Agent Orchestration](./agents/supervisor.md)
2. Learn about [Vector Database](./vector-db/milvus-setup.md) and [Retriever Factory](./vector-db/retriever-factory.md)
3. Check [API Reference](./api/endpoints.md) for integration details

### For System Architects

1. Review [System Overview](./architecture/system-overview.md) for high-level architecture
2. Understand [Agent Pipelines](./agents/test-generation.md) and [LWC Generation](./agents/lwc-generation.md)
3. Study [Milvus Connection Management](./vector-db/milvus_manager.md) for production deployment

## 🛠️ Key Capabilities

### Code Generation

- **Apex Test Generation**: 5-stage pipeline for comprehensive test coverage
- **LWC Component Creation**: 4-stage workflow for complete Lightning Web Components
- **Best Practice Integration**: Automatic adherence to Salesforce coding standards

### Intelligent Retrieval

- **Context-Aware Search**: Finds relevant code patterns across repositories
- **Multi-Collection Queries**: Searches Apex, LWC, and test code simultaneously
- **Dependency Mapping**: Automatically identifies code relationships

### Agent Coordination

- **Query Decomposition**: Breaks complex requests into manageable stages
- **Intelligent Routing**: Directs queries to the most appropriate agents
- **Follow-up Processing**: Handles multi-turn conversations with context retention

## 🔄 Documentation Status

This documentation is actively maintained and reflects the current system implementation.

- **Latest Version**: v1.2.0
- **Documentation Version**: v1.2.0
- **Last Review**: July 3, 2025

### ✅ **Completed Documentation**

- **Agent System**: All agent types documented with detailed workflows
- **Vector Database**: IBM CIO Milvus integration with connection pooling
- **API Endpoints**: Session-based FastAPI implementation
- **Generation Pipelines**: Test generation and LWC generation workflows
- **Development Setup**: Local environment configuration

### 🚧 **In Progress**

- Advanced deployment configurations
- Performance optimization guides
- Integration examples and tutorials

## 🤝 Contributing to Documentation

Found an issue or want to improve the documentation?

1. **Report Issues**: Create an issue in the main repository
2. **Suggest Improvements**: Submit a pull request with specific changes
3. **Add Examples**: Contribute practical examples and use cases
4. **Update Accuracy**: Help keep documentation aligned with code changes

## 📞 Support

- **GitHub Issues**: Technical questions and bug reports
- **Documentation Issues**: Specific documentation feedback
- **Enterprise Support**: Contact [isc-codeconnect@ibm.com](mailto:isc-codeconnect@ibm.com)

---

**📖 Happy Reading!**
