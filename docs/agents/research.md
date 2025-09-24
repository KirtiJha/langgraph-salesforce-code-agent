# Research Agent Documentation

## Overview

The Research Agent (`research_agent.py`) is the strategic planning and analysis engine of ISC-CodeConnect. It generates comprehensive, task-specific implementation plans by analyzing user queries, retrieved context, and conversation history to create detailed roadmaps for code generation, modification, explanation, and testing.

## Core Architecture

### Main Entry Point

```python
async def generate_comprehensive_prompt(
    state: AgentState,
    chunks: List | Dict,
    conversation_history: str,
    config: RunnableConfig,
    existing_code: Optional[str | List | Dict] = None,
) -> str
```

**Purpose**: Central orchestrator that routes requests to specialized flow handlers based on task analysis.

**Routing Logic**:

- Analyzes task type (Apex/LWC) and operation (query/create/modify)
- Routes to specialized planning methods
- Provides fallback to general implementation planning

## Specialized Planning Methods

### Apex Flow Handlers

#### 1. Apex Explanation Planning

```python
async def generate_apex_explanation_plan(
    state: AgentState,
    chunks: List | Dict,
    conversation_history: str,
    config: RunnableConfig,
    existing_code: Optional[str] = None,
) -> str
```

**Capabilities**:

- **Code Analysis Strategy**: Identifies key elements for explanation
- **Business Logic Focus**: Highlights core business logic and data flow
- **Salesforce Integration**: Notes specific Salesforce objects and features
- **Pattern Recognition**: Identifies notable patterns and techniques

**Output Format**: Analysis wrapped in `<start analysis>` and `<end analysis>` tags

#### 2. Apex Generation Planning

```python
async def generate_apex_generation_plan(
    state: AgentState,
    chunks: List | Dict,
    conversation_history: str,
    config: RunnableConfig,
    **additional_inputs,
) -> str
```

**Planning Focus**:

- **Architecture Design**: Defines required classes and methods
- **Object Mapping**: Identifies Salesforce objects and fields
- **Code Reuse**: Leverages existing code from context
- **Integration Patterns**: Plans specific patterns and integrations

#### 3. Apex Modification Planning

```python
async def generate_apex_modification_plan(
    state: AgentState,
    chunks: List | Dict,
    conversation_history: str,
    config: RunnableConfig,
    existing_code: Optional[str] = None,
    modification_requirements: Optional[str] = None,
) -> str
```

**Modification Strategy**:

- **Change Identification**: Specifies parts requiring modification
- **Feature Addition**: Plans new functionality integration
- **Preservation Logic**: Identifies functionality to maintain
- **Dependency Analysis**: Considers context dependencies

#### 4. Apex Test Planning

```python
async def generate_apex_test_plan(
    state: AgentState,
    chunks: List | Dict,
    conversation_history: str,
    config: RunnableConfig,
    target_code: Optional[str] = None,
    test_requirements: Optional[str] = None,
    mocking_strategy: Optional[str] = None,
) -> str
```

**Test Strategy**:

- **Coverage Planning**: Defines required test methods
- **Data Strategy**: Plans test data creation approach
- **Scenario Coverage**: Identifies methods and scenarios for testing
- **Utility Reuse**: Leverages existing mocking and test utilities

### LWC Flow Handlers

#### 1. LWC Explanation Planning

```python
async def generate_lwc_explanation_plan(
    state: AgentState,
    chunks: List | Dict,
    conversation_history: str,
    config: RunnableConfig,
    existing_lwc_code: Optional[Dict[str, str]] = None,
) -> str
```

**Component Analysis**:

- **Structure Analysis**: Component template and features
- **Functionality Review**: JavaScript functionality and data handling
- **Interaction Patterns**: Component interactions and events
- **Integration Points**: Notable patterns and integrations

#### 2. LWC Generation Planning

```python
async def generate_lwc_generation_plan(
    state: AgentState,
    chunks: List | Dict,
    conversation_history: str,
    config: RunnableConfig,
    **additional_inputs,
) -> str
```

**Component Architecture**:

- **Structure Design**: Template and controller architecture
- **UI Framework**: Lightning base components and SLDS usage
- **Data Integration**: Wire adapters and Apex method connections
- **Component Reuse**: Extension of existing components

#### 3. LWC Modification Planning

```python
async def generate_lwc_modification_plan(
    state: AgentState,
    chunks: List | Dict,
    conversation_history: str,
    config: RunnableConfig,
    existing_lwc_code: Optional[Dict[str, str]] = None,
    modification_requirements: Optional[str] = None,
) -> str
```

**Component Enhancement**:

- **Template Changes**: Required HTML template modifications
- **JavaScript Updates**: Functionality additions and modifications
- **Data Handling**: New data handling and event requirements
- **Integration Points**: Component integration from context

#### 4. LWC Jest Test Planning

```python
async def generate_lwc_jest_test_plan(
    state: AgentState,
    chunks: List | Dict,
    conversation_history: str,
    config: RunnableConfig,
    target_lwc_code: Optional[Dict[str, str]] = None,
    test_requirements: Optional[str] = None,
    testing_scenarios: Optional[List[str]] = None,
) -> str
```

**Component Testing Strategy**:

- **Behavior Testing**: Component behaviors and interactions
- **User Interaction**: Coverage for user interaction scenarios
- **Mocking Strategy**: Apex calls and wire adapter mocking
- **Utility Integration**: Test utilities from context

## Advanced Features

### Dynamic Task-Specific Planning

```python
async def generate_task_specific_plan(
    task_type: str,
    operation_type: str,
    state: AgentState,
    chunks: List | Dict,
    conversation_history: str,
    config: RunnableConfig,
    **dynamic_inputs,
) -> str
```

**Dynamic Capabilities**:

- **Flexible Routing**: Support for dynamic task type and operation combinations
- **Parameter Injection**: Dynamic input parameter handling
- **Extensible Design**: Easy addition of new task types and operations

### Flow Detection and Auto-routing

```python
def detect_flow_from_state(state: AgentState) -> tuple[str, str]
```

**Automatic Detection**:

- **Task Type Detection**: Apex vs LWC based on analysis flags
- **Operation Mapping**: Query → explanation, Create/Modify → generation/modification
- **Test Classification**: Automatic test flow detection

### Research Plan Configuration

```python
def create_research_plan_for_flow(
    flow_type: str,
    user_query: str,
    existing_code: Optional[str] = None,
    requirements: Optional[str] = None,
    **additional_params,
) -> Dict[str, Any]
```

**Configuration Features**:

- **Flow-Specific Parameters**: Tailored parameters for each flow type
- **Extensible Configuration**: Support for additional parameters
- **Type Safety**: Structured configuration with clear parameter definitions

## Context Processing

### Context Chunk Formatting

```python
def _format_context_chunks(
    context_chunks: Union[List[Document], Dict[str, Any]],
) -> str
```

**Processing Features**:

- **Multi-format Support**: Handles lists and nested dictionaries
- **Intelligent Limiting**: Processes top 5 most relevant chunks for performance
- **Metadata Integration**: Includes source information for context
- **Clean Formatting**: Structured presentation for LLM consumption

### Conversation History Integration

```python
def _format_conversation_history(conversation_history: str) -> str
```

**History Processing**:

- **Context Preservation**: Maintains conversation continuity
- **Token Management**: Prevents token limit issues
- **Clean Integration**: Structured formatting for analysis

## Analysis Output Format

### Standardized Analysis Tags

All planning methods wrap their output in standardized analysis tags:

```
<start analysis>
[Implementation plan content]
<end analysis>
```

**Benefits**:

- **Consistent Parsing**: Reliable extraction by downstream agents
- **Clear Boundaries**: Distinct separation of analysis content
- **Error Isolation**: Contained error handling within tags

### Plan Content Structure

**Explanation Plans**:

- Key elements identification
- Business logic overview
- Integration points
- Notable patterns

**Generation Plans**:

- Architecture requirements
- Component definitions
- Integration strategies
- Implementation approach

**Modification Plans**:

- Change specifications
- Preservation requirements
- Enhancement areas
- Dependency considerations

**Test Plans**:

- Coverage strategies
- Test scenarios
- Data requirements
- Utility integration

## Error Handling

### Graceful Degradation

```python
except Exception as e:
    log_agent_step("Planning Method", f"Model invocation failed: {str(e)}")
    return f"<start analysis>Unable to generate plan due to error: {str(e)}<end analysis>"
```

**Error Recovery**:

- **Consistent Format**: Maintains analysis tag structure even on errors
- **Error Context**: Provides specific error information
- **System Continuity**: Prevents cascade failures
- **Comprehensive Logging**: Detailed error tracking

### Validation and Fallbacks

- **Input Validation**: Checks for required parameters and state
- **Fallback Planning**: General implementation plan when specific flows fail
- **State Recovery**: Handles missing or malformed state information

## Integration Architecture

### Router Integration

The research agent integrates with the router through:

- **Analysis-Based Routing**: Uses query analysis for flow selection
- **State Synchronization**: Maintains consistent state across agents
- **Context Propagation**: Preserves retrieved context and conversation history

### Downstream Agent Support

**For Code Generation Agents**:

- **Implementation Roadmaps**: Detailed plans for code structure
- **Context Integration**: Relevant code examples and patterns
- **Conversation Continuity**: Previous discussion context

**For Explanation Agents**:

- **Analysis Focus**: Key elements to highlight
- **Context Relevance**: Important background information
- **Explanation Strategy**: Structured approach to code explanation

## Performance Considerations

### Optimization Strategies

- **Chunk Limiting**: Processes only top 5 relevant chunks
- **Efficient Context Formatting**: Streamlined context presentation
- **Prompt Optimization**: Concise, focused prompts for faster LLM processing
- **Caching Integration**: Leverages system caching for repeated patterns

### Token Management

- **Response Limits**: Keeps plans under 200-250 words
- **Context Truncation**: Intelligent history truncation
- **Efficient Formatting**: Minimizes token usage while preserving information

## Best Practices

### For Developers

1. **Plan Specificity**: Create focused, actionable implementation plans
2. **Context Utilization**: Leverage all available context for comprehensive planning
3. **Error Handling**: Implement robust error recovery with meaningful messages
4. **Performance Awareness**: Balance detail with processing efficiency

### For System Integration

1. **State Management**: Maintain comprehensive state for planning accuracy
2. **Flow Selection**: Use automatic flow detection for consistent routing
3. **Context Preservation**: Ensure context and conversation history are available
4. **Result Processing**: Parse analysis tags reliably for plan extraction

## Future Enhancements

### Planned Improvements

1. **Machine Learning Integration**: Learn from successful implementation patterns
2. **Adaptive Planning**: Adjust plan detail based on complexity
3. **Performance Optimization**: Advanced caching and pre-computation
4. **Multi-language Support**: Extend planning to additional programming languages

### Advanced Features

1. **Plan Validation**: Validate plan feasibility before execution
2. **Interactive Planning**: Support for plan refinement through user feedback
3. **Dependency Mapping**: Automatic dependency analysis and planning
4. **Quality Metrics**: Plan quality assessment and optimization

The Research Agent represents the strategic intelligence of ISC-CodeConnect, providing the detailed analysis and planning foundation that enables all other agents to deliver precise, context-aware assistance to users.
