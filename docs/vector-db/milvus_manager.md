# Milvus Connection Manager

The Milvus Connection Manager provides a singleton connection pooling system for managing connections to the Milvus vector database. This component abstracts the connection complexity and provides efficient connection pooling for the ISC-CodeConnect system.

## Overview

The `MilvusConnectionManager` is designed to work with IBM's hosted Milvus service (CIO shared space) and provides:

- **Singleton Pattern**: Ensures only one connection manager instance across the application
- **Connection Pooling**: Maintains multiple connections per collection for load distribution
- **Round-Robin Distribution**: Distributes queries across available connections
- **Performance Monitoring**: Tracks query execution times and provides analytics
- **Health Checking**: Monitors connection health and provides diagnostic capabilities

## Architecture

### Connection Strategy

```python
class MilvusConnectionManager:
    _instance: Optional["MilvusConnectionManager"] = None
    _connection_pool: Dict[str, List[Milvus]] = {}
    _current_conn_index: int = 0
    _collection_names = [
        "apex_code",
        "apex_test_code",
        "lwc_js_code",
        "lwc_html_code",
        "lwc_test_code",
    ]
```

### Collections

The manager handles connections to five specialized collections:

| Collection       | Purpose                             | Content Type           |
| ---------------- | ----------------------------------- | ---------------------- |
| `apex_code`      | Production Apex classes and methods | Salesforce Apex code   |
| `apex_test_code` | Apex test classes and patterns      | Test implementations   |
| `lwc_js_code`    | Lightning Web Component JavaScript  | LWC JavaScript logic   |
| `lwc_html_code`  | Lightning Web Component templates   | LWC HTML templates     |
| `lwc_test_code`  | Jest test files for LWC             | Frontend test patterns |

## Configuration

### Environment Variables

The connection manager requires these environment variables:

```bash
# Enable Milvus (set to "true" to enable)
MILVUS_ENABLED=true

# IBM CIO Milvus Service Connection
MILVUS_URI=https://your-milvus-instance.com:19530
MILVUS_USERNAME=your_username
MILVUS_APIKEY=your_api_key
MILVUS_DB_NAME=your_database_name
```

### Connection Parameters

Each connection is configured with:

- **Dynamic Fields**: Enabled for flexible metadata storage
- **Auto ID**: Automatic ID generation for documents
- **Embedding Function**: Uses the configured LLM provider embeddings
- **Collection Name**: Specific to each code type collection
- **Connection Args**: Includes URI, credentials, and database name

## Usage

### Initialization

The connection manager is initialized as a singleton during application startup:

```python
# During startup
milvus_manager = await MilvusConnectionManager.initialize_connections()

# Getting connections
connection = milvus_manager.get_connection("apex_code")
```

### Connection Pooling

The manager maintains a pool of 2 connections per collection by default:

```python
def _setup_connection_pool(self):
    """Initialize a pool of connections"""
    for collection_name in self._collection_names:
        self._connection_pool[collection_name] = []
        for _ in range(2):  # Create pool of 2 connections per collection
            try:
                conn = self._create_connection(collection_name)
                self._connection_pool[collection_name].append(conn)
            except Exception as e:
                print(f"Error creating connection for {collection_name}: {str(e)}")
```

### Round-Robin Distribution

Connections are distributed using a round-robin algorithm:

```python
def get_connection(self, collection_name: str) -> Milvus:
    """Get connection from pool with monitoring"""
    pool = self._connection_pool[collection_name]
    if not pool:
        # If pool is empty, create a new connection
        conn = self._create_connection(collection_name)
        pool.append(conn)

    conn = pool[self._current_conn_index % len(pool)]
    self._current_conn_index += 1
    return conn
```

## Performance Monitoring

### Query Time Tracking

The manager tracks query execution times:

```python
def log_query_time(self, start_time: float, end_time: float):
    """Log query execution time"""
    duration = end_time - start_time
    self._query_times.append(duration)
    if len(self._query_times) > 100:
        avg_time = sum(self._query_times) / len(self._query_times)
        print(f"Average query time: {avg_time:.2f}s")
        self._query_times = []
```

### Health Checking

Connection health is monitored through periodic checks:

```python
def check_all_connections(self) -> bool:
    """Check health of all connections in the pool"""
    try:
        for collection_name, pool in self._connection_pool.items():
            for conn in pool:
                try:
                    # Try a simple operation to verify connection
                    conn.collection.flush()
                except Exception as e:
                    print(f"Connection failed for {collection_name}: {str(e)}")
                    return False
        return True
    except Exception as e:
        print(f"Error checking connections: {str(e)}")
        return False
```

## Integration with Factory

The connection manager integrates with the `CodeRetrieverFactory`:

```python
class CodeRetrieverFactory:
    def __init__(self, persist_directory: str = settings.PERSIST_DIRECTORY):
        self.milvus_manager = (
            MilvusConnectionManager() if settings.MILVUS_ENABLED == "true" else None
        )

    def getVectorDbWithCollection(self, collection_name):
        if settings.MILVUS_ENABLED == "true":
            return self.milvus_manager.get_connection(collection_name)
        return Chroma(  # Fallback to Chroma for local development
            persist_directory=self.persist_directory,
            embedding_function=embeddings,
            collection_name=collection_name,
        )
```

## Error Handling

The manager includes comprehensive error handling:

- **Connection Failures**: Graceful fallback when connections fail
- **Pool Exhaustion**: Dynamic connection creation when pools are empty
- **Health Monitoring**: Automatic detection of failed connections
- **Logging**: Detailed error reporting for debugging

## Best Practices

### Connection Management

1. **Reuse Connections**: Always use the connection manager rather than creating direct connections
2. **Monitor Performance**: Review query time metrics regularly
3. **Health Checks**: Implement regular health checking in production
4. **Resource Cleanup**: Properly close connections during shutdown

### Configuration

1. **Environment Variables**: Use environment-specific configuration
2. **Connection Limits**: Adjust pool size based on expected load
3. **Timeout Settings**: Configure appropriate timeouts for your environment
4. **Monitoring**: Enable query time tracking in production

### Troubleshooting

Common issues and solutions:

| Issue                | Symptom                 | Solution                                           |
| -------------------- | ----------------------- | -------------------------------------------------- |
| Connection Timeout   | Slow queries            | Check network connectivity to Milvus service       |
| Authentication Error | Connection failures     | Verify MILVUS_USERNAME and MILVUS_APIKEY           |
| Collection Not Found | Query errors            | Ensure collections exist in the specified database |
| Pool Exhaustion      | Performance degradation | Increase pool size or optimize query patterns      |

## Related Documentation

- [Retriever Factory](./retriever-factory.md) - How the factory uses the connection manager
- [Milvus Setup](./milvus-setup.md) - Overall Milvus configuration and setup
- [System Overview](../architecture/system-overview.md) - High-level system architecture
