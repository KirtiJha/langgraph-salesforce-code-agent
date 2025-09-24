# Router Agent Documentation

## Overview

The Router Agent (`enhanced_route_query.py`) serves as the intelligent traffic control center of the ISC-CodeConnect system. It analyzes incoming user queries and routes them to the most appropriate specialist agent based on query type, operation intent, technology stack, and completeness.

## Core Responsibilities

### 1. Query Analysis & Classification

- **Technology Detection**: Identifies whether queries relate to Apex, Lightning Web Components (LWC), Jest tests, or general Salesforce development
- **Operation Classification**: Categorizes requests into query, create, or modify operations
- **Context Extraction**: Analyzes query context including code presence, entity references, and attachment indicators

### 2. Query Validation

- **Completeness Assessment**: Validates whether queries contain sufficient information for processing
- **Missing Information Detection**: Identifies gaps in user requests and provides helpful suggestions
- **RAG Capability Awareness**: Understands when queries can be handled through retrieval without explicit code

### 3. Intelligent Routing

- **Agent Selection**: Routes queries to specialized agents based on analysis results
- **Continuation Handling**: Manages follow-up queries and conversation continuity
- **Error Management**: Gracefully handles incomplete or problematic queries

## Key Components

### Query Analysis Pipeline

```python
async def analyze_query(state: AgentState) -> Dict
```

Uses the unified query analysis system to categorize queries across multiple dimensions:

- **Query Type**: chat, technical, followup
- **Operation Type**: query, create, modify
- **Technology Stack**: Apex, LWC, Jest tests
- **Retrieval Requirements**: Whether RAG retrieval is needed

### Query Validation System

```python
async def validate_query_completeness(state: AgentState) -> Dict
```

Sophisticated validation that considers:

- **Pre-validation Checks**: Quick pattern-based completeness assessment
- **LLM-powered Validation**: Deep semantic analysis for complex cases
- **Post-validation Overrides**: Safety checks to ensure proper routing

#### Validation Logic

The router employs a three-tier validation approach:

1. **Pre-validation Quick Checks**:

   - Test creation with code provided
   - Method test requests with code
   - Named entity references for RAG retrieval
   - Code requests with code present
   - General development questions

2. **LLM Semantic Validation**:

   - Complex query understanding
   - Context-aware completeness assessment
   - RAG capability consideration

3. **Post-validation Safety Overrides**:
   - Referenced code detection
   - Test creation target validation
   - Method signature pattern matching

### Context Extraction

```python
async def extract_query_context(query: str, analysis: Dict, state: AgentState) -> Dict
```

Extracts rich contextual information:

- **Code Detection**: Identifies code in various formats (blocks, inline, attached)
- **Entity Recognition**: Finds named classes, methods, and components
- **Reference Analysis**: Detects attachment and inline references
- **Operation Context**: Specific context for different operation types

## Routing Logic

### Agent Selection Matrix

The router uses a sophisticated decision tree to select the appropriate agent:

#### Chat Queries

- **Regular Chat**: → `chat_handler`
- **Technical Reclassification**: → Appropriate technical agent
- **History Analysis**: → `chat_handler`

#### Query Operations

- **General Development**: → `general_query_processor`
- **Apex Code**: → `apex_retriever`
- **LWC Components**: → `lwc_retriever`
- **Jest Tests**: → `jest_test_retriever`

#### Create Operations

- **Apex Classes**: → `context_analyzer`
- **Apex Tests**: → `apex_code_retriever`
- **LWC Components**: → `lwc_context_analyzer`
- **Jest Tests**: → `lwc_code_retriever`

#### Modify Operations

- **Apex Code**: → `apex_code_retriever`
- **Apex Tests**: → `test_code_retriever`
- **LWC Components**: → `lwc_code_retriever`
- **Jest Tests**: → `lwc_code_retriever`

### Special Cases

#### Continuation Handling

```python
async def determine_continuation_path(state: AgentState) -> Dict
```

- Detects continuation requests
- Maps response types to appropriate agents
- Maintains conversation context

#### Incomplete Query Handling

```python
async def handle_incomplete_query(state: AgentState, config=RunnableConfig) -> Dict
```

- Generates helpful responses for incomplete queries
- Provides specific guidance based on missing information
- Maintains conversational tone while being instructive

## Integration Points

### Dependencies

- **Unified Query Analysis**: Leverages the sophisticated query classification system
- **Chat Handler**: Integrates with conversational query processing
- **Follow-up Handler**: Manages conversation continuity and context enhancement
- **LLM Provider**: Uses both query and generation LLMs for analysis and responses

### State Management

The router maintains and updates crucial state information:

- **Analysis Results**: Comprehensive query analysis data
- **Validation Results**: Query completeness assessment
- **Query Context**: Rich contextual information
- **Routing Decisions**: Agent selection rationale

## Advanced Features

### RAG-Aware Validation

The router understands the system's RAG capabilities and knows when queries can be completed through retrieval:

- Named entity retrieval for explanations
- Code lookup for modifications
- Test target identification for test generation

### Multi-format Code Detection

Sophisticated code detection across various formats:

- **Code Blocks**: Triple backtick markdown blocks
- **Attached Code**: Structured attachment patterns
- **Inline Code**: Method signatures and class definitions
- **Salesforce Patterns**: Custom objects, triggers, and annotations

### Progressive Enhancement

The router supports query enhancement through:

- **Follow-up Context**: Previous conversation integration
- **Query Expansion**: Context-aware query enhancement
- **Intent Clarification**: Missing information identification

## Error Handling

### Graceful Degradation

- **LLM Failures**: Defaults to query completion on analysis errors
- **Routing Errors**: Falls back to error handler with detailed context
- **Validation Errors**: Assumes query completeness to prevent blocking

### Comprehensive Logging

- **Agent Steps**: Detailed logging of routing decisions
- **Validation Results**: Complete validation process tracking
- **Error Context**: Full error context and traceback capture

## Performance Considerations

### Optimization Strategies

- **Pre-validation Checks**: Quick pattern-based validation before expensive LLM calls
- **Context Caching**: Efficient context extraction and reuse
- **Parallel Processing**: Where appropriate, concurrent analysis operations

### Monitoring & Metrics

- **Processing Metrics**: Context manager integration for performance tracking
- **Routing Statistics**: Agent selection frequency and success rates
- **Validation Efficiency**: Completeness assessment accuracy

## Best Practices

### For Developers

1. **State Preservation**: Always maintain comprehensive state information for downstream agents
2. **Error Context**: Provide detailed error information for debugging
3. **Logging Strategy**: Use structured logging for routing decisions
4. **Validation Balance**: Balance thoroughness with performance in validation logic

### For System Integration

1. **Agent Contracts**: Ensure routing decisions align with agent capabilities
2. **State Consistency**: Maintain consistent state structure across the routing pipeline
3. **Error Propagation**: Properly propagate errors with sufficient context
4. **Performance Monitoring**: Track routing performance and optimization opportunities

## Configuration

### LLM Integration

- **Query LLM**: Used for validation and analysis tasks
- **Generation LLM**: Used for incomplete query response generation
- **Provider Management**: Centralized LLM provider configuration

### Routing Rules

- **Agent Mappings**: Configurable mappings between analysis results and target agents
- **Validation Thresholds**: Adjustable completeness validation criteria
- **Fallback Behavior**: Configurable error handling and fallback routing

## Future Enhancements

### Planned Improvements

1. **Machine Learning Integration**: Use ML models for improved routing accuracy
2. **Dynamic Agent Selection**: Runtime agent capability assessment
3. **Performance Optimization**: Advanced caching and prediction strategies
4. **Enhanced Context Understanding**: Deeper semantic analysis capabilities

The Router Agent represents a sophisticated orchestration layer that ensures users receive the most appropriate assistance for their specific Salesforce development needs, while maintaining high performance and reliability standards.
