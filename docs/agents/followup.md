# Follow-up Handler Documentation

## Overview

The Follow-up Handler (`alternate_followup_handler.py`) is a sophisticated conversation continuity system that enhances user queries by incorporating context from previous interactions. It transforms incomplete follow-up questions into comprehensive, standalone queries that maintain technical context and conversation flow.

## Core Architecture

### Primary Components

#### 1. FollowUpContext (DataClass)

```python
@dataclass
class FollowUpContext:
    query: str
    conversation_history: List[dict]
    current_analysis: Optional[Dict] = None
    previous_analysis: Optional[Dict] = None
```

Encapsulates all contextual information needed for follow-up processing.

#### 2. FollowUpRetriever

```python
class FollowUpRetriever:
    def __init__(self, vectorstores: Dict)
```

Enhanced retrieval system with compression and reranking capabilities for context-aware information retrieval.

#### 3. FollowUpHandler

```python
class FollowUpHandler:
    def __init__(self, retriever=None)
```

Main orchestrator that processes follow-up queries and enhances them with conversation context.

## Core Responsibilities

### 1. Follow-up Detection

- **Conversation History Analysis**: Determines if a query is a follow-up based on conversation history presence
- **Simple but Effective Logic**: Any query with conversation history is treated as a follow-up
- **State Management**: Updates query type from "technical" to "followup" when detected

### 2. Query Enhancement

- **Context Preservation**: Maintains technical details from previous conversations
- **Standalone Conversion**: Transforms incomplete questions into complete queries
- **Code Type Awareness**: Preserves Apex, LWC, and test context from conversation history

### 3. Retrieval Context Integration

- **Dynamic Context Addition**: Adds relevant code chunks to enhance understanding
- **Collection-aware Retrieval**: Uses appropriate vector stores based on conversation context
- **Performance Optimization**: Uses compression and reranking for relevant results

## Key Features

### Enhanced Follow-up Detection

```python
def _is_followup(self, context: FollowUpContext) -> bool
```

**Detection Strategy**:

- **Primary Rule**: Presence of conversation history indicates follow-up
- **Comprehensive Coverage**: Any previous messages trigger follow-up processing
- **Zero False Negatives**: Ensures no follow-up context is lost

### Intelligent Query Enhancement

```python
async def _enhance_query(self, context: FollowUpContext) -> str
```

**Enhancement Process**:

1. **History Formatting**: Structures conversation history with technical context
2. **LLM-powered Enhancement**: Uses specialized prompts for query expansion
3. **Context Preservation**: Maintains class names, features, and technical details
4. **Intent Clarification**: Converts ambiguous requests into specific queries

#### Enhancement Examples

**Implementation Requests**:

- `"can you create an apex class showing the implementation"` → `"Create an Apex class implementation for [topic discussed in previous messages]"`
- `"show me the code"` → `"Provide the [Apex/LWC] code implementation for [context from conversation]"`

**Modification Requests**:

- `"Add error handling"` → `"Add error handling to the AccountProcessor apex class implementation"`
- `"Make it better"` → `"Optimize the SOQL queries in the previously generated AccountProcessor class"`

**Test Enhancement**:

- `"Add more coverage"` → `"Add test methods to cover negative scenarios in the AccountProcessorTest class"`
- `"Test edge cases"` → `"Add edge case test methods to the previously generated Jest test suite"`

### Advanced Retrieval Integration

```python
class FollowUpRetriever:
    def __init__(self, vectorstores: Dict):
        self.compressor = FlashrankRerank(
            top_n=3,
            score_threshold=0.65,
            model="ms-marco-TinyBERT-L-2-v2"
        )
```

**Retrieval Features**:

- **Multi-collection Support**: Searches across multiple vector stores simultaneously
- **Advanced Compression**: Uses FlashrankRerank for result optimization
- **MMR Search**: Implements Maximum Marginal Relevance for diverse results
- **Error Resilience**: Graceful handling of collection access failures

### Conversation History Management

```python
def _extract_conversation_history(self, state: Dict) -> List[dict]
```

**History Processing**:

- **Extended Context Window**: Captures last 8 messages for comprehensive context
- **Technical Context Extraction**: Preserves analysis metadata (Apex, LWC, operation type)
- **Message Indexing**: Maintains message order for context understanding
- **Role Distinction**: Differentiates between human and assistant messages

**Context Enrichment**:

```python
context = {
    "type": "technical",
    "is_apex": analysis.get("is_apex", False),
    "is_lwc": analysis.get("is_lwc", False),
    "is_test": analysis.get("is_test_class", False),
    "operation": analysis.get("operation_type")
}
```

### Retrieval Context Decision Logic

```python
def _needs_retrieval_context(self, state: AgentState, context: FollowUpContext) -> bool
```

**Decision Factors**:

- **Follow-up Priority**: Always includes retrieval for follow-up queries
- **Implementation Needs**: Detects requests for code examples or implementations
- **Modification Context**: Considers previous code modification requirements
- **Create Operation Optimization**: Skips retrieval when code context already exists

## Integration Architecture

### State Management

The handler maintains and updates critical state information:

- **Follow-up Flag**: Sets `is_followup` flag for downstream processing
- **Query Type Update**: Modifies query type from "technical" to "followup"
- **Collection Results**: Stores retrieval results for subsequent agents
- **Enhanced Queries**: Provides enriched query context

### LLM Integration

- **Query LLM**: Uses specialized LLM for query enhancement
- **Structured Prompts**: Employs domain-specific prompts for technical context
- **Error Handling**: Graceful fallback to original query on LLM failures

### Router Integration

The follow-up handler integrates seamlessly with the router agent:

```python
# In enhanced_route_query.py
if messages:
    followup_handler = FollowUpHandler(retriever) if analysis.get("requires_retrieval", True) else FollowUpHandler()
    enhanced_query = await followup_handler.process_followup(state)
    if enhanced_query != state["query"]:
        state["original_query"] = state["query"]
        state["query"] = enhanced_query
```

## Advanced Features

### Technical Context Preservation

- **Code Type Recognition**: Maintains awareness of Apex vs LWC vs Test contexts
- **Class Name Retention**: Preserves specific class and component names
- **Operation Continuity**: Maintains create/modify/query operation context

### Conversation Flow Management

- **Message Threading**: Tracks conversation flow across multiple interactions
- **Context Windows**: Optimizes context window size for relevant history
- **Intent Propagation**: Carries user intent across conversation turns

### Performance Optimization

- **Lazy Retrieval**: Only performs retrieval when necessary
- **Result Caching**: Stores retrieval results in state for reuse
- **Compression**: Uses advanced ranking models for result optimization

## Error Handling

### Resilient Design

- **LLM Failures**: Falls back to original query on enhancement errors
- **Retrieval Errors**: Continues processing without retrieval context
- **History Extraction**: Handles malformed conversation history gracefully

### Comprehensive Logging

- **Process Tracking**: Detailed logs of enhancement decisions
- **Performance Monitoring**: Tracks retrieval and enhancement performance
- **Error Context**: Captures full error context for debugging

## Configuration

### Retrieval Parameters

```python
search_kwargs={
    "k": k,
    "fetch_k": settings.FETCH_K,
    "param": {"ef": settings.EF},
    "lambda_mult": 0.7,
}
```

### Compression Settings

```python
FlashrankRerank(
    top_n=3,
    score_threshold=0.65,
    model="ms-marco-TinyBERT-L-2-v2"
)
```

## Best Practices

### For Developers

1. **Context Window Management**: Balance context richness with performance
2. **Enhancement Quality**: Ensure enhanced queries maintain user intent
3. **Retrieval Efficiency**: Use appropriate collection filtering
4. **Error Recovery**: Always provide graceful fallbacks

### For System Integration

1. **State Consistency**: Maintain consistent state structure across handlers
2. **Router Coordination**: Ensure proper integration with routing logic
3. **Performance Monitoring**: Track enhancement quality and retrieval efficiency
4. **Memory Management**: Optimize conversation history storage

## Future Enhancements

### Planned Improvements

1. **Semantic Similarity**: Use embedding-based conversation similarity
2. **Context Summarization**: Intelligent summarization of long conversations
3. **Intent Prediction**: Predictive enhancement based on conversation patterns
4. **Performance Caching**: Advanced caching strategies for repeated patterns

### Advanced Features

1. **Multi-turn Planning**: Anticipate follow-up questions for proactive enhancement
2. **Context Ranking**: Prioritize conversation elements by relevance
3. **Adaptive Windows**: Dynamic context window sizing based on conversation complexity
4. **Cross-session Memory**: Maintain context across user sessions

The Follow-up Handler represents a sophisticated conversation management system that ensures continuity and context preservation in multi-turn technical conversations, enhancing user experience while maintaining system performance and reliability.
