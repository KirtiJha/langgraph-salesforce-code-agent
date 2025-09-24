# 🏠 Welcome to ISC-CodeConnect Wiki

> **Your comprehensive guide to the Multi-Agent RAG Salesforce Code Assistant**

---

## 🎯 What is ISC-CodeConnect?

ISC-CodeConnect is a sophisticated **multi-agent Retrieval-Augmented Generation (RAG) system** specifically designed for Salesforce development. Built with LangGraph and powered by IBM WatsonX.ai Granite models, it orchestrates a network of specialized AI agents to provide intelligent code analysis, generation, and testing support.

### 🌟 Key Capabilities

- **🤖 9 Specialized Agents** working in orchestrated pipelines
- **⚡ Intelligent Code Generation** for Apex classes, test methods, and Lightning Web Components
- **🗄️ IBM CIO Milvus Integration** with production-grade vector database
- **🔍 Context-Aware Retrieval** across 5 specialized code collections
- **🔄 Session-Based API** with streaming responses and state management

---

## 🚀 Quick Navigation

### 📚 **Documentation & Guides**

| Section                                       | Description                  | Quick Links                                                                                                                                     |
| --------------------------------------------- | ---------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| 🚀 **[Getting Started](Getting-Started)**     | Setup and first steps        | [Prerequisites](Getting-Started#prerequisites) • [Installation](Getting-Started#installation) • [First Run](Getting-Started#first-run)          |
| 🤖 **[Agent System](Agent-System-Overview)**  | Complete agent ecosystem     | [Core Agents](Agent-System-Overview#core-agents) • [Pipelines](Agent-System-Overview#pipelines) • [Workflows](Agent-System-Overview#workflows)  |
| 🏗️ **[Architecture](Architecture-Deep-Dive)** | System design and components | [Overview](Architecture-Deep-Dive#overview) • [Data Flow](Architecture-Deep-Dive#data-flow) • [Integration](Architecture-Deep-Dive#integration) |

### 🔧 **Development & Technical**

| Section                                         | Description                         | Quick Links                                                                                                                                |
| ----------------------------------------------- | ----------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ |
| 🔧 **[Development Guide](Development-Guide)**   | Developer resources                 | [Setup](Development-Guide#setup) • [Code Structure](Development-Guide#structure) • [Testing](Development-Guide#testing)                    |
| 📡 **[API Reference](API-Documentation)**       | REST API documentation              | [Endpoints](API-Documentation#endpoints) • [Auth](API-Documentation#authentication) • [Examples](API-Documentation#examples)               |
| 🗄️ **[Vector Database](Vector-Database-Guide)** | Milvus configuration and management | [Setup](Vector-Database-Guide#setup) • [Collections](Vector-Database-Guide#collections) • [Performance](Vector-Database-Guide#performance) |

### 🎯 **Usage & Examples**

| Section                                                         | Description                      | Quick Links                                                                                                                                                      |
| --------------------------------------------------------------- | -------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 🎯 **[Use Cases](Use-Cases-and-Examples)**                      | Practical examples and tutorials | [Code Gen](Use-Cases-and-Examples#code-generation) • [Testing](Use-Cases-and-Examples#test-creation) • [LWC](Use-Cases-and-Examples#lwc-development)             |
| 🔒 **[Security & Best Practices](Security-and-Best-Practices)** | Production guidelines            | [Security](Security-and-Best-Practices#security) • [Performance](Security-and-Best-Practices#performance) • [Deployment](Security-and-Best-Practices#deployment) |
| ❓ **[FAQ & Troubleshooting](FAQ-and-Troubleshooting)**         | Common issues and solutions      | [Setup Issues](FAQ-and-Troubleshooting#setup) • [Runtime Errors](FAQ-and-Troubleshooting#runtime) • [Performance](FAQ-and-Troubleshooting#performance)           |

---

## 🤖 Agent System at a Glance

### Core Orchestration Agents

```mermaid
graph LR
    A[User Query] --> B[Supervisor Agent]
    B --> C[Router Agent]
    C --> D[Query Analysis Agent]
    D --> E[Research Agent]
    E --> F[Specialized Agents]
    F --> G[Response Generation]
```

| Agent          | Purpose                               | Key Features                          |
| -------------- | ------------------------------------- | ------------------------------------- |
| **Supervisor** | Query decomposition and orchestration | Stage management, execution planning  |
| **Router**     | Query analysis and agent selection    | Intent classification, agent routing  |
| **Research**   | Detailed analysis and planning        | Context preparation, roadmap creation |

### Generation Pipelines

- **🧪 Test Generation Pipeline** - 5-stage Apex test generation workflow
- **⚡ LWC Generation Pipeline** - 4-stage Lightning Web Component creation
- **🔄 Follow-up Processing** - Multi-turn conversation enhancement

---

## 🗄️ Vector Database Architecture

### IBM CIO Milvus Integration

- **5 Specialized Collections** for different code types
- **Connection Pooling** with health monitoring
- **Batch Processing** for optimal performance
- **Context-Aware Retrieval** with intelligent filtering

| Collection       | Content                   | Usage                     |
| ---------------- | ------------------------- | ------------------------- |
| `apex_code`      | Apex classes and triggers | Code analysis, generation |
| `apex_test_code` | Test classes and patterns | Test generation           |
| `lwc_js_code`    | JavaScript controllers    | LWC logic implementation  |
| `lwc_html_code`  | HTML templates            | UI component generation   |
| `lwc_test_code`  | Jest test files           | Frontend testing          |

---

## 📊 System Statistics

### Current Version: **v1.2.0** (July 2025)

| Metric          | Value | Description                 |
| --------------- | ----- | --------------------------- |
| **Agents**      | 9     | Specialized AI agents       |
| **Collections** | 5     | Vector database collections |
| **Languages**   | 3     | Apex, JavaScript, HTML      |
| **Pipelines**   | 2     | Test and LWC generation     |

---

## 🔗 Repository Resources

### 📁 **Main Documentation**

- **[Main README](https://github.ibm.com/BPManagementTools/isc-code-connect-agent/blob/main/README.md)** - Project overview and setup
- **[Documentation Directory](https://github.ibm.com/BPManagementTools/isc-code-connect-agent/tree/main/docs)** - Complete documentation
- **[Agent Documentation](https://github.ibm.com/BPManagementTools/isc-code-connect-agent/tree/main/docs/agents)** - Individual agent guides

### 🔧 **Development Resources**

- **[Source Code](https://github.ibm.com/BPManagementTools/isc-code-connect-agent/tree/main/src)** - Application source code
- **[API Endpoints](https://github.ibm.com/BPManagementTools/isc-code-connect-agent/tree/main/api)** - REST API implementation
- **[Frontend](https://github.ibm.com/BPManagementTools/isc-code-connect-agent/tree/main/frontend)** - Next.js frontend application

---

## 📞 Support & Community

### 🆘 **Getting Help**

- **[GitHub Issues](https://github.ibm.com/BPManagementTools/isc-code-connect-agent/issues)** - Bug reports and feature requests
- **[GitHub Discussions](https://github.ibm.com/BPManagementTools/isc-code-connect-agent/discussions)** - Community discussions
- **[FAQ & Troubleshooting](FAQ-and-Troubleshooting)** - Common issues and solutions

### 🤝 **Contributing**

- **[Contributing Guidelines](Contributing)** - How to contribute to the project
- **[Development Guide](Development-Guide)** - Developer setup and workflow
- **[Code Standards](Development-Guide#code-standards)** - Coding standards and practices

### 📧 **Enterprise Support**

For enterprise support and custom implementations:
**[isc-codeconnect@ibm.com](mailto:isc-codeconnect@ibm.com)**

---

## 🔄 Latest Updates

### v1.2.0 Highlights (July 2025)

- ✅ **Enhanced multi-turn conversations** with improved context retention
- ✅ **Improved error handling** across all agent types
- ✅ **IBM CIO Milvus integration** with connection pooling
- ✅ **Comprehensive documentation** with 9 agent types documented
- ✅ **Session-based API** with streaming responses

### 📋 **What's Next**

- 🚧 Advanced deployment configurations
- 🚧 Performance optimization guides
- 🚧 Integration tutorials and examples
- 🚧 Multi-language support expansion

---

**Built with ❤️ by the ISC-CodeConnect Team**

_Last updated: July 3, 2025_
