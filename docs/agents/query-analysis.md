# Query Analysis Documentation

## Overview

The Query Analysis system (`unified_query_analysis.py`) is the intelligent classification engine of ISC-CodeConnect. It provides sophisticated, multi-dimensional analysis of user queries to enable precise routing and context-aware processing throughout the system.

## Core Architecture

### Data Models

#### UnifiedQueryAnalysis (Primary Model)
```python
class UnifiedQueryAnalysis(BaseModel):
    query_type: Literal["chat", "technical", "followup"]
    operation_type: Literal["query", "create", "modify"]
    is_lwc: bool = False
    is_apex: bool = False
    is_test_class: bool = False
    is_jest_test: bool = False
    requires_retrieval: bool = True
    collection_name: Optional[Union[str, List[str]]]
    modification_context: Optional[ModificationContext] = None
```

**Key Features**:
- **Pydantic Validation**: Ensures data integrity and consistency
- **Field Validators**: Automatic collection name assignment and modification context setup
- **Mutual Exclusivity**: Prevents conflicting technology flags
- **Smart Defaults**: Intelligent fallback values based on context

#### ModificationContext (Specialized Model)
```python
class ModificationContext(BaseModel):
    refers_to_previous_code: bool = False
    target_code_type: Literal["main", "test"] = "main"
    operation_type: Literal["modify"] = "modify"
```

**Purpose**: Provides structured context for modification operations, enabling precise handling of code changes and test updates.

## Analysis Dimensions

### 1. Query Type Classification

#### Technical Queries
- **Code-related requests**: Implementation, architecture, debugging
- **Best practices**: Performance, security, patterns
- **Technical explanations**: Existing code analysis
- **API/Integration questions**: Service connections, data flow

#### Chat Queries (Non-technical)
- **General interactions**: Greetings, acknowledgments, thanks
- **Process questions**: Project management, timelines
- **Administrative queries**: Non-technical clarifications
- **Personal interactions**: Conversational elements

#### Follow-up Queries (Context-dependent)
- **References to previous code**: Modifications, improvements
- **Clarification requests**: Additional details, explanations
- **Feature additions**: Building on previous implementations
- **Error handling**: Enhancements to existing solutions

### 2. Operation Type Classification

#### Query Operations (Information-focused)
```
Indicators: explain, describe, show, help understand, clarify, review
```
- **Code explanation**: Understanding existing implementations
- **Best practices**: Architecture and pattern guidance
- **Performance analysis**: Optimization recommendations
- **Documentation**: Standards and guidelines

#### Create Operations (New implementation)
```
Indicators: write, create, implement, generate, build, develop
```
- **New classes/components**: Fresh implementations
- **Feature creation**: New functionality development
- **Test generation**: New test coverage
- **Integration development**: New API endpoints

#### Modify Operations (Changes to existing)
```
Indicators: update, change, fix, improve, enhance, optimize, add to
```
- **Code improvements**: Performance and quality enhancements
- **Feature additions**: Extending existing functionality
- **Bug fixes**: Issue resolution
- **Security enhancements**: Vulnerability remediation

### 3. Technology Stack Detection

#### Apex Classification (`is_apex = true`)
**Primary Focus Areas**:
- **Backend/server-side logic**: Business rule implementation
- **Database operations**: SOQL/DML operations
- **Triggers and handlers**: Event-driven processing
- **Async processing**: Batch/Queueable jobs
- **API development**: REST/SOAP services

**Key Indicators**: `class, trigger, SOQL, DML, database, async, REST, API`

#### LWC Classification (`is_lwc = true`)
**Primary Focus Areas**:
- **Frontend component development**: UI implementation
- **Component logic**: JavaScript functionality
- **Component properties**: `@api, @track, @wire` decorators
- **DOM manipulation**: User interface interactions
- **Event handling**: Component communication

**Key Indicators**: `LWC, component, wire, track, api, template, html, javascript`

#### Test Classification

**Apex Tests (`is_test_class = true`)**:
- **Test classes**: Apex unit testing
- **Coverage requirements**: Test completeness
- **Mock implementations**: Test doubles
- **Assert statements**: Validation logic

**Jest Tests (`is_jest_test = true`)**:
- **LWC component testing**: Frontend test coverage
- **DOM testing**: UI interaction validation
- **Event simulation**: Component behavior testing
- **Mock service calls**: Service integration testing

### 4. Mutual Exclusivity Rules

The system enforces strict mutual exclusivity to prevent conflicting classifications:

```python
def _validate_technical_flags(analysis: Dict) -> Dict:
    # Ensure LWC and Apex are mutually exclusive
    if analysis["is_lwc"] and analysis["is_apex"]:
        # Resolution logic based on test context
        if analysis["is_jest_test"]:
            analysis["is_apex"] = False
        elif analysis["is_test_class"]:
            analysis["is_lwc"] = False
```

**Validation Rules**:
- **Apex ↔ LWC**: Cannot be both simultaneously
- **Test Association**: `is_test_class` forces Apex, `is_jest_test` forces LWC
- **Primary Focus**: Determines classification based on query's main intent

## Advanced Features

### Intelligent Collection Assignment

```python
@field_validator("collection_name", mode="before")
@classmethod
def set_collection_name(cls, v, info) -> Union[str, List[str]]:
```

**Assignment Logic**:
- **Apex Tests**: `["apex_test_code"]`
- **Apex Code**: `["apex_code"]`
- **Jest Tests**: `["lwc_test_code"]`
- **LWC Components**: `["lwc_js_code", "lwc_html_code"]`
- **General Queries**: `["apex_code", "lwc_js_code"]`

### Modification Context Management

```python
@field_validator("modification_context", mode="before")
@classmethod
def validate_modification_context(cls, v, info) -> Optional[ModificationContext]:
```

**Context Creation**:
- **Automatic initialization** for modify operations
- **Follow-up detection** for conversation continuity
- **Target type determination** (main vs test code)

### Follow-up Enhancement

```python
def _enhance_followup_context(analysis: Dict, state: AgentState) -> Dict:
```

**Enhancement Features**:
- **Technical context preservation**: Maintains Apex/LWC flags from previous queries
- **Modification context inheritance**: Builds on previous code changes
- **State continuity**: Ensures conversation flow consistency

## Analysis Examples

### LWC Examples

**Component Creation**:
```json
{
    "query_type": "technical",
    "operation_type": "create",
    "is_lwc": true,
    "is_apex": false,
    "is_test_class": false,
    "is_jest_test": false,
    "requires_retrieval": true
}
```

**Component Testing**:
```json
{
    "query_type": "technical",
    "operation_type": "create",
    "is_lwc": true,
    "is_apex": false,
    "is_test_class": false,
    "is_jest_test": true,
    "requires_retrieval": true
}
```

### Apex Examples

**Class Creation**:
```json
{
    "query_type": "technical",
    "operation_type": "create",
    "is_lwc": false,
    "is_apex": true,
    "is_test_class": false,
    "is_jest_test": false,
    "requires_retrieval": true
}
```

**Test Creation**:
```json
{
    "query_type": "technical",
    "operation_type": "create",
    "is_lwc": false,
    "is_apex": true,
    "is_test_class": true,
    "is_jest_test": false,
    "requires_retrieval": true
}
```

### Follow-up Examples

**Modification Request**:
```json
{
    "query_type": "followup",
    "operation_type": "modify",
    "is_lwc": false,
    "is_apex": true,
    "is_test_class": false,
    "is_jest_test": false,
    "requires_retrieval": true,
    "modification_context": {
        "refers_to_previous_code": true,
        "target_code_type": "main",
        "operation_type": "modify"
    }
}
```

## Integration Points

### Router Integration
The analysis system provides the foundation for intelligent routing:
- **Agent Selection**: Analysis results drive routing decisions
- **Context Preparation**: Provides rich context for downstream agents
- **Collection Targeting**: Ensures appropriate retrieval strategies

### State Management
Analysis results are integrated throughout the system:
- **Current Analysis**: Active query classification
- **Previous Analysis**: Historical context for follow-ups
- **State Enhancement**: Continuous context building

### LLM Integration
Uses structured output for reliable classification:
```python
structured_llm = query_llm.with_structured_output(UnifiedQueryAnalysis)
analysis = await structured_llm.ainvoke(messages)
```

## Comprehensive Prompt Engineering

### Analysis Prompt Structure

The system uses a sophisticated prompt that includes:

1. **Classification Rules**: Detailed guidelines for each dimension
2. **Example Scenarios**: Comprehensive examples for each category
3. **Mutual Exclusivity**: Clear rules for conflicting classifications
4. **Edge Cases**: Handling of complex or ambiguous queries

### Key Prompt Features

**Technical Precision**:
- Clear distinction between Apex and LWC contexts
- Specific indicators for each technology
- Comprehensive operation type definitions

**Context Awareness**:
- Follow-up detection and handling
- Modification context preservation
- Test association rules

**Error Prevention**:
- Mutual exclusivity enforcement
- Default fallback strategies
- Validation checkpoints

## Error Handling

### Graceful Degradation
```python
except Exception as e:
    log_agent_step("Query Analysis", f"Error in analysis: {str(e)}")
    return {
        "query_type": "technical",
        "operation_type": "query",
        "is_lwc": False,
        "is_apex": True,
        "is_test_class": False,
        "is_jest_test": False,
        "requires_retrieval": True,
        "collection_name": ["apex_code"],
        "modification_context": None,
    }
```

**Fallback Strategy**:
- **Conservative defaults**: Assumes technical Apex query
- **Safe retrieval**: Enables code lookup capability
- **Error logging**: Captures issues for debugging
- **System continuity**: Prevents processing failures

### Validation Layers
1. **Pydantic Model Validation**: Schema enforcement
2. **Field Validators**: Smart defaults and assignments
3. **Post-processing Validation**: Consistency checks
4. **Mutual Exclusivity**: Conflict resolution

## Performance Considerations

### Optimization Strategies
- **Structured Output**: Eliminates JSON parsing overhead
- **Validator Caching**: Efficient field validation
- **State Reuse**: Leverages previous analysis context
- **Prompt Engineering**: Minimizes LLM processing complexity

### Monitoring & Metrics
- **Classification Accuracy**: Analysis quality tracking
- **Processing Time**: Performance measurement
- **Error Rates**: System reliability monitoring
- **Context Preservation**: Follow-up effectiveness

## Best Practices

### For Developers

1. **Model Extensions**: Use Pydantic validators for custom logic
2. **Prompt Maintenance**: Keep examples current and comprehensive
3. **Validation Logic**: Ensure consistency across analysis dimensions
4. **Error Handling**: Implement robust fallback strategies

### For System Integration

1. **Analysis Consumption**: Properly utilize all analysis dimensions
2. **State Management**: Maintain analysis history for follow-ups
3. **Collection Mapping**: Use collection assignments for targeted retrieval
4. **Context Flow**: Preserve modification context across interactions

## Future Enhancements

### Planned Improvements
1. **Machine Learning Integration**: Use ML models for improved classification accuracy
2. **Semantic Understanding**: Enhanced context comprehension
3. **Pattern Recognition**: Learn from historical classification patterns
4. **Dynamic Prompts**: Adaptive prompt engineering based on performance

### Advanced Features
1. **Multi-language Support**: Analysis for multiple programming languages
2. **Confidence Scoring**: Classification certainty metrics
3. **Custom Validators**: Domain-specific validation rules
4. **Analysis Caching**: Performance optimization for repeated patterns

The Query Analysis system represents the intelligent foundation of ISC-CodeConnect, enabling precise understanding of user intent and facilitating accurate routing and context-aware processing throughout the entire system.
