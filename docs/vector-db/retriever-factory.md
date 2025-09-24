# Retriever Factory

The `CodeRetrieverFactory` is the central component for creating and managing document retrievers across different code types and vector stores. It provides a unified interface for accessing Salesforce code embeddings while abstracting the underlying vector database complexity.

## Overview

The factory pattern provides:

- **Unified Interface**: Single entry point for all retrieval operations
- **Multiple Backends**: Support for both Milvus (production) and Chroma (development)
- **Specialized Retrievers**: Custom retrievers for different code types and use cases
- **Caching Support**: State-based caching for improved performance
- **Batch Processing**: Efficient batch retrieval operations
- **Filter Support**: Advanced filtering capabilities for precise retrieval

## Architecture

### Core Components

```python
class CodeRetrieverFactory:
    def __init__(self, persist_directory: str = settings.PERSIST_DIRECTORY):
        self.persist_directory = persist_directory
        self.milvus_manager = (
            MilvusConnectionManager() if settings.MILVUS_ENABLED == "true" else None
        )

        # Initialize vectorstores for all collections
        self.stores = {
            "apex_code": self.getVectorDbWithCollection("apex_code"),
            "apex_test_code": self.getVectorDbWithCollection("apex_test_code"),
            "lwc_js_code": self.getVectorDbWithCollection("lwc_js_code"),
            "lwc_html_code": self.getVectorDbWithCollection("lwc_html_code"),
            "lwc_test_code": self.getVectorDbWithCollection("lwc_test_code"),
        }
```

### Vector Store Abstraction

The factory abstracts vector store access through a unified method:

```python
def getVectorDbWithCollection(self, collection_name):
    if settings.MILVUS_ENABLED == "true":
        return self.milvus_manager.get_connection(collection_name)
    return Chroma(
        persist_directory=self.persist_directory,
        embedding_function=embeddings,
        collection_name=collection_name,
    )
```

## Specialized Retrievers

### 1. Batch Retriever

Handles concurrent retrieval across multiple queries:

```python
class BatchRetriever:
    """Enhanced retriever with batch processing capabilities and filter support"""

    async def batch_invoke(self, queries: List[Dict], top_n: Optional[int] = None) -> Dict[str, List[Document]]:
        """Batch retrieve documents with filter support and proper metadata processing"""
```

**Features:**

- Concurrent query processing
- Automatic caching
- Filter support
- Metadata processing
- Error handling

### 2. LWC Retriever

Specialized for Lightning Web Component code:

```python
class LWCRetriever:
    """Enhanced LWC retriever with batch support"""

    def __init__(self, js_store: Milvus, html_store: Milvus, apex_dependency_retriever: ApexDependencyRetriever):
        self.js_store = js_store
        self.html_store = html_store
        self.apex_dependency_retriever = apex_dependency_retriever
```

**Capabilities:**

- Parallel JS and HTML retrieval
- Apex dependency detection
- Cross-component relationship mapping
- Batch processing support

### 3. Apex Test Retriever

Handles Apex test pattern retrieval:

```python
class ApexTestRetriever:
    """Enhanced Apex test retriever with batch processing support"""

    def invoke(self, query_text: str, top_n: Optional[int] = None) -> Dict[str, List[Document]]:
        return {
            "test_patterns": test_chunks,
            "implementations": impl_chunks,
        }
```

**Features:**

- Test pattern matching
- Implementation examples
- Filter-aware retrieval
- Batch operations

### 4. Jest Test Retriever

Specialized for LWC Jest testing:

```python
class JestTestRetriever:
    """Enhanced Jest test retriever with batch processing support"""
```

**Capabilities:**

- LWC test pattern retrieval
- Component-test correlation
- Dependency tracking
- Batch processing

### 5. Fallback Retriever

Implements intelligent fallback strategies:

```python
class FallbackRetriever:
    """Retriever that implements fallback logic using state cache with batch support"""

    def invoke(self, query: str, top_n: Optional[int] = None) -> List[Document]:
        # Try with strict filtering first
        if self.filter_config:
            chunks = base_retriever.invoke(query)
            # Fall back if no results
            if not chunks:
                base_retriever = self.factory._get_base_retriever(self.store, None)
                chunks = compression_retriever.invoke(query)
```

**Strategy:**

1. Try with filters first
2. Fall back to unfiltered search if no results
3. Cache results for future queries
4. Support batch operations

## Retrieval Strategies

### Search Types

The factory supports multiple search strategies:

| Strategy       | Use Case                            | Configuration              |
| -------------- | ----------------------------------- | -------------------------- |
| **MMR**        | Diverse results with low redundancy | `search_type="mmr"`        |
| **Similarity** | Most relevant exact matches         | `search_type="similarity"` |
| **Filtered**   | Precise component/class targeting   | Custom expressions         |

### Compression and Reranking

Advanced relevance scoring through compression retrievers:

```python
def create_compression_retriever(self, base_retriever, top_n: int = 3):
    """Create compression retriever with FlashRank reranking"""
    compressor = FlashrankRerank(model="ms-marco-MiniLM-L-12-v2", top_n=top_n)
    return ContextualCompressionRetriever(
        base_compressor=compressor,
        base_retriever=base_retriever
    )
```

### Filter Support

Advanced filtering for precise targeting:

```python
def _get_base_retriever(self, store, filter_config: Optional[Dict] = None):
    if filter_config:
        search_kwargs = {
            "k": 50,
            "search_type": "similarity",
            "param": {"ef": settings.EF},
            "expr": None,  # Will be set based on filter
        }

        # Convert filter to Milvus expression
        if "class_name" in filter_config:
            search_kwargs["expr"] = f'class_name == "{filter_config["class_name"]}"'
        elif "component_name" in filter_config:
            search_kwargs["expr"] = f'component_name == "{filter_config["component_name"]}"'
```

## Batch Processing

### Concurrent Operations

The factory implements efficient batch processing:

```python
async def batch_retrieve(
    self,
    collection_name: str,
    queries: List[Dict],
    state: Optional[Dict] = None,
    filter_config: Optional[Dict] = None,
    top_n: int = 3,
) -> Dict[str, List[Document]]:
    """Batch retrieve documents with filter support and proper metadata processing"""
```

**Process:**

1. Check cache for existing results
2. Group uncached queries into batches
3. Process batches concurrently
4. Apply metadata processing
5. Cache results for future use

### Batch Size Management

```python
# Add embedding batch size limit
self.max_batch_size = 10  # Can be adjusted based on API limits

# Process queries in batches
for i in range(0, len(queries_to_process), self.max_batch_size):
    batch = queries_to_process[i : i + self.max_batch_size]
```

## Caching Strategy

### State-Based Caching

The factory implements intelligent caching:

```python
def _get_cache_key(self, collection_name: str, query: str) -> str:
    """Generate cache key for query"""
    query_hash = hashlib.md5(query.encode()).hexdigest()
    return f"cache_{collection_name}_{query_hash}"

def _get_from_state_cache(self, state: Dict, cache_key: str) -> Optional[List[Document]]:
    """Get cached results from state"""
    return state.get(cache_key)

def _store_in_state_cache(self, state: Dict, cache_key: str, chunks: List[Document]):
    """Store results in state cache"""
    state[cache_key] = chunks
```

### Cache Benefits

- **Performance**: Eliminates redundant vector searches
- **Consistency**: Ensures same query returns same results
- **Resource Efficiency**: Reduces load on vector database
- **Session Continuity**: Maintains context across agent interactions

## Usage Patterns

### Basic Retrieval

```python
# Initialize factory
factory = CodeRetrieverFactory()

# Get simple retriever
retriever = factory.get_retriever("apex_code", state=agent_state)
results = retriever.invoke("authentication methods")
```

### Filtered Retrieval

```python
# Get retriever with class filter
filter_config = {"class_name": "AccountController"}
retriever = factory.get_retriever(
    "apex_code",
    state=agent_state,
    filter_config=filter_config
)
results = retriever.invoke("SOQL queries")
```

### LWC Component Retrieval

```python
# Get LWC retriever for both JS and HTML
retriever = factory.get_retriever(
    ["lwc_js_code", "lwc_html_code"],
    state=agent_state
)
results = retriever.invoke("lightning datatable")
# Returns: {"js": [...], "html": [...], "apex_dependencies": [...]}
```

### Test Pattern Retrieval

```python
# Get Apex test retriever
test_retriever = factory.get_apex_test_retriever(state=agent_state)
results = test_retriever.invoke("mock test patterns")
# Returns: {"test_patterns": [...], "implementations": [...]}
```

### Batch Operations

```python
# Batch retrieval
queries = [
    {"query": "authentication"},
    {"query": "data validation"},
    {"query": "error handling"}
]

results = await factory.batch_retrieve(
    "apex_code",
    queries,
    state=agent_state,
    top_n=5
)
```

## Performance Optimization

### Connection Management

- Uses connection pooling through `MilvusConnectionManager`
- Round-robin distribution for load balancing
- Automatic connection health monitoring

### Query Optimization

- Intelligent batch sizing based on API limits
- Concurrent processing where possible
- Compression/reranking for relevance
- Metadata processing for compatibility

### Memory Management

- Efficient caching with hash-based keys
- State-based cache management
- Automatic cleanup and rotation

## Error Handling

### Graceful Degradation

```python
try:
    # Try primary retrieval method
    chunks = compression_retriever.invoke(query)
except Exception as e:
    # Fall back to basic retrieval
    chunks = base_retriever.invoke(query)
    print(f"Warning: Compression retrieval failed: {str(e)}")
```

### Recovery Strategies

1. **Filter Fallback**: Remove filters if no results found
2. **Backend Fallback**: Switch from Milvus to Chroma if needed
3. **Batch Recovery**: Process individual queries if batch fails
4. **Cache Recovery**: Use cached results when available

## Configuration

### Environment Settings

The factory respects these configuration options:

```python
# Vector database settings
MILVUS_ENABLED=true
PERSIST_DIRECTORY=/path/to/chroma/db

# Performance settings
FETCH_K=100
EF=200
MAX_TOKENS=32000
TEMPERATURE=0.1
```

### Runtime Configuration

```python
# Adjust batch size for your environment
factory.max_batch_size = 20

# Configure compression retriever
top_n = 5  # Number of results after reranking
```

## Related Documentation

- [Milvus Connection Manager](./milvus_manager.md) - Connection pooling and management
- [Milvus Setup](./milvus-setup.md) - Overall Milvus configuration
- [Agent Architecture](../agents/overview.md) - How agents use retrievers
- [System Overview](../architecture/system-overview.md) - High-level architecture
