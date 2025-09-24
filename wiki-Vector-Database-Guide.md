# 🗄️ Vector Database Guide

> **Complete guide to Milvus vector database setup, management, and optimization for ISC-CodeConnect**

---

## 🎯 Overview

ISC-CodeConnect uses **Milvus** as its vector database to store and retrieve contextual information for the multi-agent system. The system leverages **IBM CIO hosted Milvus** in production with sophisticated connection pooling, collection management, and retrieval optimization.

### 🌟 **Key Features**

- **IBM CIO Integration**: Production-grade hosted Milvus service
- **Connection Pooling**: Efficient connection management with health monitoring
- **Multi-Collection Architecture**: Specialized collections for different content types
- **Batch Processing**: Optimized retrieval for concurrent agent operations
- **Real-time Updates**: Dynamic collection updates and maintenance

---

## 🏗️ Architecture Overview

### 📊 **Vector Database Architecture**

```mermaid
graph TB
    subgraph "ISC-CodeConnect Application"
        APP[Agent System]
        FACTORY[Retriever Factory]
        MANAGER[Milvus Manager]
    end

    subgraph "Connection Layer"
        POOL[Connection Pool]
        HEALTH[Health Monitor]
        CACHE[Query Cache]
    end

    subgraph "IBM CIO Milvus Production"
        MILVUS[(Milvus Cluster)]

        subgraph "Collections"
            APEX[(Apex Best Practices)]
            TEST[(Test Patterns)]
            LWC[(LWC Components)]
            TRIGGER[(Trigger Patterns)]
            INTEGRATION[(Integration Patterns)]
        end
    end

    subgraph "Local Development"
        LOCAL_MILVUS[(Local Milvus)]
        DOCKER[Docker Container]
    end

    APP --> FACTORY
    FACTORY --> MANAGER
    MANAGER --> POOL
    POOL --> HEALTH
    POOL --> CACHE

    HEALTH --> MILVUS
    CACHE --> MILVUS
    POOL --> MILVUS

    MILVUS --> APEX
    MILVUS --> TEST
    MILVUS --> LWC
    MILVUS --> TRIGGER
    MILVUS --> INTEGRATION

    MANAGER -.-> LOCAL_MILVUS
    LOCAL_MILVUS -.-> DOCKER

    style MILVUS fill:#4caf50
    style MANAGER fill:#ff9800
    style POOL fill:#2196f3
```

---

## 🚀 Production Setup (IBM CIO)

### 🔐 **Connection Configuration**

ISC-CodeConnect connects to IBM CIO hosted Milvus using secure credentials and connection pooling.

```python
# Production configuration
MILVUS_CONFIG = {
    "host": "milvus.cio.ibm.com",  # IBM CIO endpoint
    "port": 19530,
    "user": "isc_codeconnect_prod",
    "password": "${MILVUS_PASSWORD}",  # From secret manager
    "secure": True,
    "pool_size": 10,
    "max_retries": 3,
    "timeout": 30
}
```

### 🏭 **Connection Manager**

```python
# src/retrievers/milvus_manager.py
import asyncio
from typing import Dict, List, Optional
from pymilvus import connections, Collection, DataType, FieldSchema, CollectionSchema
import logging

class MilvusManager:
    """
    Production-grade Milvus connection manager with pooling and health monitoring.

    Features:
    - Connection pooling with automatic failover
    - Health monitoring and automatic recovery
    - Query caching for performance optimization
    - Comprehensive error handling and logging
    """

    def __init__(self):
        self.config = self._load_config()
        self.connection_pool = ConnectionPool(self.config)
        self.health_monitor = HealthMonitor(self)
        self.query_cache = QueryCache()
        self.logger = logging.getLogger(__name__)

        # Collection mappings
        self.collections = {
            "apex_best_practices": "sf_apex_best_practices_v2",
            "test_patterns": "sf_test_patterns_v2",
            "lwc_components": "sf_lwc_components_v2",
            "trigger_patterns": "sf_trigger_patterns_v2",
            "integration_patterns": "sf_integration_patterns_v2"
        }

    async def initialize(self):
        """Initialize connection pool and verify collection access"""
        try:
            await self.connection_pool.initialize()
            await self._verify_collections()
            await self.health_monitor.start()

            self.logger.info("Milvus manager initialized successfully")

        except Exception as e:
            self.logger.error(f"Failed to initialize Milvus manager: {e}")
            raise ConnectionError(f"Milvus initialization failed: {e}")

    async def health_check(self) -> bool:
        """Comprehensive health check for Milvus connections"""
        try:
            connection = await self.connection_pool.get_connection()

            # Test basic connectivity
            collections = connections.list_collections(using=connection.alias)

            # Test query capability
            test_collection = self.collections["apex_best_practices"]
            if test_collection in collections:
                collection = Collection(test_collection, using=connection.alias)
                collection.load()

                # Simple vector search test
                search_result = collection.search(
                    data=[[0.1] * 1536],  # Test embedding
                    anns_field="embedding",
                    param={"metric_type": "IP", "params": {"nprobe": 10}},
                    limit=1
                )

                self.logger.debug(f"Health check successful, test search returned {len(search_result)} results")
                return True
            else:
                self.logger.warning(f"Collection {test_collection} not found during health check")
                return False

        except Exception as e:
            self.logger.error(f"Health check failed: {e}")
            return False

        finally:
            if connection:
                await self.connection_pool.return_connection(connection)
```

### 🔄 **Connection Pooling**

```python
class ConnectionPool:
    """
    Efficient connection pool with automatic failover and load balancing.
    """

    def __init__(self, config: Dict):
        self.config = config
        self.pool = asyncio.Queue(maxsize=config["pool_size"])
        self.active_connections = {}
        self.connection_stats = {}
        self.lock = asyncio.Lock()

    async def initialize(self):
        """Initialize connection pool with healthy connections"""
        for i in range(self.config["pool_size"]):
            try:
                connection = await self._create_connection(f"pool_conn_{i}")
                await self.pool.put(connection)

            except Exception as e:
                logging.error(f"Failed to create pool connection {i}: {e}")
                # Continue with fewer connections if some fail

    async def get_connection(self) -> MilvusConnection:
        """Get a healthy connection from the pool"""
        async with self.lock:
            try:
                # Try to get connection from pool
                connection = await asyncio.wait_for(
                    self.pool.get(),
                    timeout=self.config.get("acquire_timeout", 5.0)
                )

                # Verify connection health
                if await self._verify_connection_health(connection):
                    self.active_connections[connection.alias] = connection
                    return connection
                else:
                    # Connection unhealthy, create new one
                    await self._refresh_connection(connection)
                    return await self.get_connection()

            except asyncio.TimeoutError:
                # Pool exhausted, create temporary connection
                logging.warning("Connection pool exhausted, creating temporary connection")
                return await self._create_temporary_connection()

    async def return_connection(self, connection: MilvusConnection):
        """Return connection to pool"""
        async with self.lock:
            if connection.alias in self.active_connections:
                del self.active_connections[connection.alias]

                # Verify connection is still healthy before returning to pool
                if await self._verify_connection_health(connection):
                    await self.pool.put(connection)
                else:
                    # Connection unhealthy, refresh it
                    await self._refresh_connection(connection)
```

---

## 📚 Collection Architecture

### 🗂️ **Collection Schemas**

Each collection is optimized for specific content types with appropriate indexing strategies.

```python
# Collection schema definitions
COLLECTION_SCHEMAS = {
    "sf_apex_best_practices_v2": {
        "description": "Apex coding standards, patterns, and optimization techniques",
        "fields": [
            {"name": "id", "type": DataType.INT64, "is_primary": True, "auto_id": True},
            {"name": "content", "type": DataType.VARCHAR, "max_length": 65535},
            {"name": "embedding", "type": DataType.FLOAT_VECTOR, "dim": 1536},
            {"name": "metadata", "type": DataType.JSON},
            {"name": "category", "type": DataType.VARCHAR, "max_length": 100},
            {"name": "complexity_score", "type": DataType.FLOAT},
            {"name": "best_practice_score", "type": DataType.FLOAT},
            {"name": "last_updated", "type": DataType.INT64},
            {"name": "source_url", "type": DataType.VARCHAR, "max_length": 500},
            {"name": "tags", "type": DataType.ARRAY, "element_type": DataType.VARCHAR, "max_length": 50}
        ],
        "index_config": {
            "field_name": "embedding",
            "index_type": "IVF_FLAT",
            "metric_type": "IP",  # Inner Product for normalized embeddings
            "params": {"nlist": 1024}
        }
    },

    "sf_test_patterns_v2": {
        "description": "Test class templates, mock patterns, and testing methodologies",
        "fields": [
            {"name": "id", "type": DataType.INT64, "is_primary": True, "auto_id": True},
            {"name": "content", "type": DataType.VARCHAR, "max_length": 65535},
            {"name": "embedding", "type": DataType.FLOAT_VECTOR, "dim": 1536},
            {"name": "metadata", "type": DataType.JSON},
            {"name": "test_type", "type": DataType.VARCHAR, "max_length": 50},  # unit, integration, e2e
            {"name": "coverage_score", "type": DataType.FLOAT},
            {"name": "sobjects", "type": DataType.ARRAY, "element_type": DataType.VARCHAR, "max_length": 50},
            {"name": "mock_strategy", "type": DataType.VARCHAR, "max_length": 100},
            {"name": "last_updated", "type": DataType.INT64}
        ],
        "index_config": {
            "field_name": "embedding",
            "index_type": "IVF_PQ",  # Product Quantization for larger collection
            "metric_type": "IP",
            "params": {"nlist": 2048, "m": 16, "nbits": 8}
        }
    },

    "sf_lwc_components_v2": {
        "description": "Lightning Web Component patterns, examples, and best practices",
        "fields": [
            {"name": "id", "type": DataType.INT64, "is_primary": True, "auto_id": True},
            {"name": "content", "type": DataType.VARCHAR, "max_length": 65535},
            {"name": "embedding", "type": DataType.FLOAT_VECTOR, "dim": 1536},
            {"name": "metadata", "type": DataType.JSON},
            {"name": "component_type", "type": DataType.VARCHAR, "max_length": 100},
            {"name": "framework_features", "type": DataType.ARRAY, "element_type": DataType.VARCHAR, "max_length": 50},
            {"name": "complexity_level", "type": DataType.VARCHAR, "max_length": 20},  # basic, intermediate, advanced
            {"name": "responsive_design", "type": DataType.BOOL},
            {"name": "accessibility_score", "type": DataType.FLOAT},
            {"name": "last_updated", "type": DataType.INT64}
        ],
        "index_config": {
            "field_name": "embedding",
            "index_type": "HNSW",  # Hierarchical NSW for fast similarity search
            "metric_type": "IP",
            "params": {"M": 16, "efConstruction": 200}
        }
    }
}
```

### 🔧 **Collection Management**

```python
class CollectionManager:
    """Manage Milvus collections with automated maintenance"""

    def __init__(self, milvus_manager: MilvusManager):
        self.manager = milvus_manager
        self.logger = logging.getLogger(__name__)

    async def create_collection(self, collection_name: str, schema_config: Dict):
        """Create collection with optimized schema and indexing"""
        try:
            connection = await self.manager.connection_pool.get_connection()

            # Create field schemas
            fields = []
            for field_config in schema_config["fields"]:
                field = FieldSchema(
                    name=field_config["name"],
                    dtype=field_config["type"],
                    is_primary=field_config.get("is_primary", False),
                    auto_id=field_config.get("auto_id", False),
                    max_length=field_config.get("max_length"),
                    dim=field_config.get("dim")
                )
                fields.append(field)

            # Create collection schema
            schema = CollectionSchema(
                fields=fields,
                description=schema_config["description"]
            )

            # Create collection
            collection = Collection(
                name=collection_name,
                schema=schema,
                using=connection.alias
            )

            # Create index
            index_config = schema_config["index_config"]
            collection.create_index(
                field_name=index_config["field_name"],
                index_params={
                    "index_type": index_config["index_type"],
                    "metric_type": index_config["metric_type"],
                    "params": index_config["params"]
                }
            )

            self.logger.info(f"Collection '{collection_name}' created successfully")

        except Exception as e:
            self.logger.error(f"Failed to create collection '{collection_name}': {e}")
            raise

        finally:
            await self.manager.connection_pool.return_connection(connection)

    async def get_collection_stats(self, collection_name: str) -> Dict:
        """Get comprehensive collection statistics"""
        try:
            connection = await self.manager.connection_pool.get_connection()
            collection = Collection(collection_name, using=connection.alias)

            stats = {
                "name": collection_name,
                "num_entities": collection.num_entities,
                "description": collection.description,
                "schema": {
                    "fields": [
                        {
                            "name": field.name,
                            "type": str(field.dtype),
                            "description": field.description
                        }
                        for field in collection.schema.fields
                    ]
                },
                "indexes": []
            }

            # Get index information
            for field in collection.schema.fields:
                if field.dtype in [DataType.FLOAT_VECTOR, DataType.BINARY_VECTOR]:
                    try:
                        index_info = collection.index(field.name)
                        stats["indexes"].append({
                            "field": field.name,
                            "index_type": index_info.params.get("index_type"),
                            "metric_type": index_info.params.get("metric_type")
                        })
                    except:
                        pass  # No index on this field

            return stats

        except Exception as e:
            self.logger.error(f"Failed to get stats for collection '{collection_name}': {e}")
            raise

        finally:
            await self.manager.connection_pool.return_connection(connection)
```

---

## 🔍 Retrieval Optimization

### 🏭 **Retriever Factory**

The retriever factory provides a unified interface for accessing different collection types with optimized retrieval strategies.

```python
# src/retrievers/retriever_factory.py
from typing import Dict, List, Optional, Union
from langchain.vectorstores import Milvus
from langchain.schema import Document

class RetrieverFactory:
    """
    Factory for creating optimized retrievers for different collection types.

    Features:
    - Collection-specific optimization strategies
    - Batch processing capabilities
    - Adaptive similarity thresholds
    - Result filtering and ranking
    """

    def __init__(self):
        self.milvus_manager = MilvusManager()
        self.retriever_cache = {}
        self.optimization_configs = self._load_optimization_configs()

    def get_retriever(self, collection_type: str) -> OptimizedRetriever:
        """Get optimized retriever for specific collection type"""

        if collection_type in self.retriever_cache:
            return self.retriever_cache[collection_type]

        # Create collection-specific retriever
        collection_name = self.milvus_manager.collections[collection_type]
        optimization_config = self.optimization_configs[collection_type]

        retriever = OptimizedRetriever(
            collection_name=collection_name,
            milvus_manager=self.milvus_manager,
            optimization_config=optimization_config
        )

        self.retriever_cache[collection_type] = retriever
        return retriever

    def _load_optimization_configs(self) -> Dict:
        """Load collection-specific optimization configurations"""
        return {
            "apex_best_practices": {
                "similarity_threshold": 0.75,
                "max_documents": 15,
                "rerank_enabled": True,
                "filter_strategies": ["complexity_score", "best_practice_score"],
                "search_params": {"nprobe": 20}
            },
            "test_patterns": {
                "similarity_threshold": 0.70,
                "max_documents": 20,
                "rerank_enabled": True,
                "filter_strategies": ["coverage_score", "test_type"],
                "search_params": {"nprobe": 16}
            },
            "lwc_components": {
                "similarity_threshold": 0.72,
                "max_documents": 12,
                "rerank_enabled": True,
                "filter_strategies": ["complexity_level", "accessibility_score"],
                "search_params": {"ef": 100}  # HNSW parameter
            },
            "trigger_patterns": {
                "similarity_threshold": 0.78,
                "max_documents": 10,
                "rerank_enabled": False,
                "filter_strategies": ["complexity_score"],
                "search_params": {"nprobe": 25}
            },
            "integration_patterns": {
                "similarity_threshold": 0.76,
                "max_documents": 8,
                "rerank_enabled": True,
                "filter_strategies": ["complexity_score"],
                "search_params": {"nprobe": 18}
            }
        }
```

### ⚡ **Optimized Retriever**

```python
class OptimizedRetriever:
    """
    High-performance retriever with collection-specific optimizations.
    """

    def __init__(self, collection_name: str, milvus_manager: MilvusManager, optimization_config: Dict):
        self.collection_name = collection_name
        self.manager = milvus_manager
        self.config = optimization_config
        self.embedding_model = self._initialize_embedding_model()
        self.reranker = CrossEncoderReranker() if optimization_config["rerank_enabled"] else None

    async def get_relevant_documents(self, query: str, **kwargs) -> List[Document]:
        """Retrieve relevant documents with optimization strategies"""

        # Generate query embedding
        query_embedding = await self.embedding_model.aembed_query(query)

        # Prepare search parameters
        search_params = {
            **self.config["search_params"],
            **kwargs.get("search_params", {})
        }

        limit = kwargs.get("limit", self.config["max_documents"])
        similarity_threshold = kwargs.get("similarity_threshold", self.config["similarity_threshold"])

        # Execute search
        results = await self._search_vectors(
            query_embedding=query_embedding,
            limit=limit * 2,  # Retrieve more for filtering
            search_params=search_params
        )

        # Apply filtering strategies
        filtered_results = await self._apply_filters(results, kwargs.get("filters", {}))

        # Apply similarity threshold
        relevant_results = [
            result for result in filtered_results
            if result.metadata.get("score", 0) >= similarity_threshold
        ]

        # Rerank if enabled
        if self.reranker and len(relevant_results) > 1:
            relevant_results = await self.reranker.rerank(query, relevant_results)

        # Return top results
        return relevant_results[:limit]

    async def batch_retrieve(self, queries: List[str], **kwargs) -> List[List[Document]]:
        """Batch retrieve for multiple queries efficiently"""

        # Generate embeddings in batch
        query_embeddings = await self.embedding_model.aembed_documents(queries)

        # Execute batch search
        tasks = []
        for i, embedding in enumerate(query_embeddings):
            task = self._search_vectors(
                query_embedding=embedding,
                limit=kwargs.get("limit", self.config["max_documents"]),
                search_params=kwargs.get("search_params", self.config["search_params"])
            )
            tasks.append(task)

        # Execute searches concurrently
        batch_results = await asyncio.gather(*tasks)

        # Process results
        processed_results = []
        for i, results in enumerate(batch_results):
            # Apply filtering and reranking for each query
            filtered = await self._apply_filters(results, kwargs.get("filters", {}))

            if self.reranker:
                filtered = await self.reranker.rerank(queries[i], filtered)

            processed_results.append(filtered)

        return processed_results

    async def _search_vectors(self, query_embedding: List[float], limit: int, search_params: Dict) -> List[Document]:
        """Execute vector search against Milvus collection"""

        connection = await self.manager.connection_pool.get_connection()

        try:
            collection = Collection(self.collection_name, using=connection.alias)
            collection.load()

            # Execute search
            search_results = collection.search(
                data=[query_embedding],
                anns_field="embedding",
                param={
                    "metric_type": "IP",
                    "params": search_params
                },
                limit=limit,
                output_fields=["content", "metadata", "category", "tags"]
            )

            # Convert to Document objects
            documents = []
            for hit in search_results[0]:
                doc = Document(
                    page_content=hit.entity.get("content"),
                    metadata={
                        **hit.entity.get("metadata", {}),
                        "score": hit.score,
                        "category": hit.entity.get("category"),
                        "tags": hit.entity.get("tags", []),
                        "collection": self.collection_name
                    }
                )
                documents.append(doc)

            return documents

        except Exception as e:
            logging.error(f"Vector search failed for collection {self.collection_name}: {e}")
            raise

        finally:
            await self.manager.connection_pool.return_connection(connection)
```

---

## 🛠️ Development Setup

### 🐳 **Local Development with Docker**

For local development, you can run Milvus using Docker Compose:

```yaml
# docker-compose.milvus.yml
version: "3.8"

services:
  etcd:
    container_name: milvus-etcd
    image: quay.io/coreos/etcd:v3.5.5
    environment:
      - ETCD_AUTO_COMPACTION_MODE=revision
      - ETCD_AUTO_COMPACTION_RETENTION=1000
      - ETCD_QUOTA_BACKEND_BYTES=4294967296
      - ETCD_SNAPSHOT_COUNT=50000
    volumes:
      - milvus_etcd:/etcd
    command: etcd -advertise-client-urls=http://127.0.0.1:2379 -listen-client-urls http://0.0.0.0:2379 --data-dir /etcd
    healthcheck:
      test: ["CMD", "etcdctl", "endpoint", "health"]
      interval: 30s
      timeout: 20s
      retries: 3

  minio:
    container_name: milvus-minio
    image: minio/minio:RELEASE.2023-03-20T20-16-18Z
    environment:
      MINIO_ACCESS_KEY: minioadmin
      MINIO_SECRET_KEY: minioadmin
    ports:
      - "9001:9001"
      - "9000:9000"
    volumes:
      - milvus_minio:/minio_data
    command: minio server /minio_data --console-address ":9001"
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9000/minio/health/live"]
      interval: 30s
      timeout: 20s
      retries: 3

  milvus:
    container_name: milvus-standalone
    image: milvusdb/milvus:v2.3.4
    command: ["milvus", "run", "standalone"]
    security_opt:
      - seccomp:unconfined
    environment:
      ETCD_ENDPOINTS: etcd:2379
      MINIO_ADDRESS: minio:9000
    volumes:
      - milvus_data:/var/lib/milvus
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:9091/healthz"]
      interval: 30s
      start_period: 90s
      timeout: 20s
      retries: 3
    ports:
      - "19530:19530"
      - "9091:9091"
    depends_on:
      - "etcd"
      - "minio"

volumes:
  milvus_etcd:
  milvus_minio:
  milvus_data:
```

### 🏃‍♂️ **Local Setup Script**

```bash
#!/bin/bash
# scripts/setup_local_milvus.sh

echo "Setting up local Milvus for development..."

# Start Milvus services
docker-compose -f docker-compose.milvus.yml up -d

# Wait for Milvus to be ready
echo "Waiting for Milvus to be ready..."
for i in {1..30}; do
    if curl -f http://localhost:9091/healthz &>/dev/null; then
        echo "Milvus is ready!"
        break
    fi
    echo "Waiting... ($i/30)"
    sleep 2
done

# Initialize collections
echo "Initializing collections..."
python scripts/initialize_collections.py --environment=local

echo "Local Milvus setup complete!"
echo "Milvus available at: localhost:19530"
echo "Minio console: http://localhost:9001 (minioadmin/minioadmin)"
```

### 🔧 **Collection Initialization**

```python
# scripts/initialize_collections.py
import asyncio
import argparse
from src.retrievers.milvus_manager import MilvusManager
from src.retrievers.collection_schemas import COLLECTION_SCHEMAS

async def initialize_collections(environment: str):
    """Initialize Milvus collections for development or production"""

    # Configure for environment
    if environment == "local":
        config = {
            "host": "localhost",
            "port": 19530,
            "user": "",
            "password": "",
            "secure": False
        }
    else:
        config = {
            "host": os.getenv("MILVUS_HOST"),
            "port": int(os.getenv("MILVUS_PORT", "19530")),
            "user": os.getenv("MILVUS_USER"),
            "password": os.getenv("MILVUS_PASSWORD"),
            "secure": True
        }

    manager = MilvusManager(config)
    await manager.initialize()

    collection_manager = CollectionManager(manager)

    # Create all collections
    for collection_name, schema_config in COLLECTION_SCHEMAS.items():
        try:
            print(f"Creating collection: {collection_name}")
            await collection_manager.create_collection(collection_name, schema_config)
            print(f"✅ Collection {collection_name} created successfully")

        except Exception as e:
            print(f"❌ Failed to create collection {collection_name}: {e}")

    print("Collection initialization complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--environment", choices=["local", "production"], default="local")
    args = parser.parse_args()

    asyncio.run(initialize_collections(args.environment))
```

---

## 📊 Performance Optimization

### ⚡ **Query Optimization Strategies**

```python
class QueryOptimizer:
    """Optimize Milvus queries for different use cases"""

    def __init__(self):
        self.performance_monitor = PerformanceMonitor()
        self.query_analyzer = QueryAnalyzer()

    async def optimize_search_params(self, collection_type: str, query_complexity: float) -> Dict:
        """Dynamically optimize search parameters based on query complexity"""

        base_params = {
            "apex_best_practices": {"nprobe": 20},
            "test_patterns": {"nprobe": 16},
            "lwc_components": {"ef": 100},
            "trigger_patterns": {"nprobe": 25},
            "integration_patterns": {"nprobe": 18}
        }

        params = base_params.get(collection_type, {"nprobe": 20})

        # Adjust based on query complexity
        if query_complexity > 0.8:
            # High complexity - increase search thoroughness
            if "nprobe" in params:
                params["nprobe"] = min(params["nprobe"] * 2, 256)
            elif "ef" in params:
                params["ef"] = min(params["ef"] * 2, 500)
        elif query_complexity < 0.3:
            # Low complexity - optimize for speed
            if "nprobe" in params:
                params["nprobe"] = max(params["nprobe"] // 2, 8)
            elif "ef" in params:
                params["ef"] = max(params["ef"] // 2, 50)

        return params

    async def adaptive_limit(self, collection_type: str, query_type: str) -> int:
        """Determine optimal retrieval limit based on query type"""

        limits = {
            ("apex_best_practices", "code_generation"): 15,
            ("apex_best_practices", "analysis"): 20,
            ("test_patterns", "test_generation"): 25,
            ("test_patterns", "analysis"): 15,
            ("lwc_components", "component_generation"): 12,
            ("lwc_components", "styling"): 8,
            ("trigger_patterns", "trigger_generation"): 10,
            ("integration_patterns", "api_integration"): 8
        }

        return limits.get((collection_type, query_type), 15)
```

### 🧠 **Caching Strategy**

```python
class VectorQueryCache:
    """Intelligent caching for vector search results"""

    def __init__(self):
        self.redis_client = redis.Redis.from_url(os.getenv("REDIS_URL"))
        self.cache_ttl = 3600  # 1 hour
        self.embedding_cache = {}

    async def get_cached_results(self, query_hash: str) -> Optional[List[Document]]:
        """Retrieve cached search results"""
        try:
            cached_data = await self.redis_client.get(f"vector_search:{query_hash}")
            if cached_data:
                return pickle.loads(cached_data)
        except Exception as e:
            logging.warning(f"Cache retrieval failed: {e}")
        return None

    async def cache_results(self, query_hash: str, results: List[Document]):
        """Cache search results with TTL"""
        try:
            serialized_results = pickle.dumps(results)
            await self.redis_client.setex(
                f"vector_search:{query_hash}",
                self.cache_ttl,
                serialized_results
            )
        except Exception as e:
            logging.warning(f"Cache storage failed: {e}")

    def generate_query_hash(self, query: str, collection: str, params: Dict) -> str:
        """Generate deterministic hash for query caching"""
        query_data = {
            "query": query,
            "collection": collection,
            "params": sorted(params.items())
        }
        query_string = json.dumps(query_data, sort_keys=True)
        return hashlib.sha256(query_string.encode()).hexdigest()
```

---

## 🔧 Maintenance & Monitoring

### 📊 **Health Monitoring**

```python
class MilvusHealthMonitor:
    """Comprehensive health monitoring for Milvus operations"""

    def __init__(self, milvus_manager: MilvusManager):
        self.manager = milvus_manager
        self.metrics = {
            "connection_health": {},
            "query_performance": {},
            "collection_stats": {},
            "error_rates": {}
        }

    async def start_monitoring(self):
        """Start continuous health monitoring"""
        while True:
            try:
                await self._check_connection_health()
                await self._monitor_query_performance()
                await self._collect_collection_stats()
                await asyncio.sleep(60)  # Check every minute

            except Exception as e:
                logging.error(f"Health monitoring error: {e}")
                await asyncio.sleep(30)  # Shorter retry interval on error

    async def _check_connection_health(self):
        """Monitor connection pool health"""
        pool_stats = await self.manager.connection_pool.get_stats()

        self.metrics["connection_health"] = {
            "timestamp": datetime.utcnow().isoformat(),
            "active_connections": len(pool_stats["active"]),
            "available_connections": pool_stats["available"],
            "failed_connections": pool_stats["failed"],
            "average_response_time": pool_stats["avg_response_time"]
        }

        # Alert if connection health is poor
        if pool_stats["failed"] > pool_stats["total"] * 0.2:  # >20% failed
            await self._send_alert("High connection failure rate detected")

    async def _monitor_query_performance(self):
        """Monitor query performance across collections"""
        for collection_name in self.manager.collections.values():
            try:
                # Run test query to measure performance
                start_time = time.time()
                await self._test_query(collection_name)
                response_time = time.time() - start_time

                self.metrics["query_performance"][collection_name] = {
                    "response_time": response_time,
                    "timestamp": datetime.utcnow().isoformat()
                }

                # Alert if response time is too high
                if response_time > 5.0:  # 5 second threshold
                    await self._send_alert(f"Slow query performance on {collection_name}: {response_time:.2f}s")

            except Exception as e:
                logging.error(f"Performance monitoring failed for {collection_name}: {e}")
```

### 🔄 **Data Pipeline Management**

```python
class DataPipelineManager:
    """Manage data ingestion and updates for vector collections"""

    def __init__(self, milvus_manager: MilvusManager):
        self.manager = milvus_manager
        self.update_queue = asyncio.Queue()
        self.batch_size = 100

    async def start_pipeline(self):
        """Start data pipeline for continuous updates"""
        await asyncio.gather(
            self._process_update_queue(),
            self._scheduled_maintenance(),
            self._monitor_data_freshness()
        )

    async def add_documents(self, collection_type: str, documents: List[Dict]):
        """Add new documents to collection"""
        await self.update_queue.put({
            "action": "insert",
            "collection_type": collection_type,
            "documents": documents
        })

    async def update_documents(self, collection_type: str, document_updates: List[Dict]):
        """Update existing documents in collection"""
        await self.update_queue.put({
            "action": "update",
            "collection_type": collection_type,
            "documents": document_updates
        })

    async def _process_update_queue(self):
        """Process queued data updates in batches"""
        batch = []

        while True:
            try:
                # Collect batch of updates
                for _ in range(self.batch_size):
                    try:
                        update = await asyncio.wait_for(self.update_queue.get(), timeout=1.0)
                        batch.append(update)
                    except asyncio.TimeoutError:
                        break

                if batch:
                    await self._execute_batch_updates(batch)
                    batch.clear()

                await asyncio.sleep(5)  # Brief pause between batches

            except Exception as e:
                logging.error(f"Batch processing error: {e}")
                await asyncio.sleep(30)
```

---

## 📚 Best Practices

### 🎯 **Performance Guidelines**

1. **Connection Management**

   - Use connection pooling for production deployments
   - Monitor connection health and implement automatic failover
   - Set appropriate timeouts and retry strategies

2. **Index Optimization**

   - Choose appropriate index types for your use case:
     - `IVF_FLAT`: Good balance of speed and accuracy
     - `IVF_PQ`: Memory efficient for large collections
     - `HNSW`: Fastest for similarity search
   - Tune index parameters based on collection size and query patterns

3. **Query Optimization**

   - Use batch operations when possible
   - Implement result caching for frequently accessed data
   - Set appropriate similarity thresholds to filter irrelevant results
   - Use collection-specific search parameters

4. **Monitoring and Maintenance**
   - Implement comprehensive health monitoring
   - Set up alerting for performance degradation
   - Regular collection maintenance and optimization
   - Monitor resource usage and scale accordingly

### 🔒 **Security Considerations**

```python
# Security best practices implementation
class SecureMilvusManager(MilvusManager):
    """Enhanced Milvus manager with security features"""

    def __init__(self):
        super().__init__()
        self.encryption_key = os.getenv("MILVUS_ENCRYPTION_KEY")
        self.access_logger = logging.getLogger("milvus.access")

    async def secure_search(self, user_id: str, collection_type: str, query: str, **kwargs) -> List[Document]:
        """Secure search with access logging and data filtering"""

        # Log access attempt
        self.access_logger.info(f"User {user_id} accessing {collection_type} with query: {query[:100]}...")

        # Verify user permissions
        if not await self._verify_collection_access(user_id, collection_type):
            raise PermissionError(f"User {user_id} not authorized for collection {collection_type}")

        # Execute search
        results = await self.search(collection_type, query, **kwargs)

        # Filter sensitive data based on user permissions
        filtered_results = await self._filter_sensitive_data(user_id, results)

        return filtered_results

    async def _verify_collection_access(self, user_id: str, collection_type: str) -> bool:
        """Verify user has access to specific collection"""
        # Implement your authorization logic here
        return True

    async def _filter_sensitive_data(self, user_id: str, results: List[Document]) -> List[Document]:
        """Filter sensitive information from results"""
        # Implement data filtering based on user permissions
        return results
```

---

## 🚀 Next Steps

### 🏗️ **Advanced Configuration**

Ready to optimize your vector database setup? Explore our **[Architecture Deep Dive](Architecture-Deep-Dive)** for technical implementation details.

### 🤖 **Agent Integration**

Learn how agents use the vector database in our **[Agent System Overview](Agent-System-Overview)** guide.

### 🔧 **Development**

Want to extend the vector database functionality? Check our **[Development Guide](Development-Guide)** for contribution guidelines.

### 🎯 **Practical Usage**

See the vector database in action with our **[Use Cases and Examples](Use-Cases-and-Examples)** guide.

---

_The vector database is the knowledge foundation of ISC-CodeConnect. Proper setup and optimization ensure fast, accurate, and reliable AI-assisted development._ 🗄️✨
