from typing import Optional, Dict, List
from langchain_milvus import Milvus
from src.config.settings import settings
from src.core.llm import LLMProvider
import time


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
    _query_times: List[float] = []

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(MilvusConnectionManager, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if not self._initialized:
            self._embeddings = LLMProvider().embeddings
            self._connection_pool = {}
            self._current_conn_index = 0
            self._initialized = True
            if settings.MILVUS_ENABLED == "true":
                self._setup_connection_pool()

    def _create_connection(self, collection_name: str) -> Milvus:
        """Create a new Milvus connection for a collection"""
        return Milvus(
            enable_dynamic_field=True,
            auto_id=True,
            embedding_function=self._embeddings,
            collection_name=collection_name,
            connection_args={
                "uri": settings.MILVUS_URI,
                "user": settings.MILVUS_USERNAME,
                "password": settings.MILVUS_APIKEY,
                "db_name": settings.MILVUS_DB_NAME,
            },
        )

    def _setup_connection_pool(self):
        """Initialize a pool of connections"""
        for collection_name in self._collection_names:
            self._connection_pool[collection_name] = []
            for _ in range(2):  # Create a pool of 5 connections per collection
                try:
                    conn = self._create_connection(collection_name)
                    self._connection_pool[collection_name].append(conn)
                except Exception as e:
                    print(f"Error creating connection for {collection_name}: {str(e)}")

    @classmethod
    async def initialize_connections(cls):
        """Initialize all Milvus connections during startup"""
        instance = cls()
        if not settings.MILVUS_ENABLED == "true":
            return instance

        # The pool is already set up in __init__, no need to recreate connections here
        return instance

    def get_connection(self, collection_name: str) -> Milvus:
        """Get connection from pool with monitoring"""
        if collection_name not in self._connection_pool:
            raise ValueError(f"No connection pool for {collection_name}")

        start_time = time.time()

        # Simple round-robin connection selection
        pool = self._connection_pool[collection_name]
        if not pool:
            # If pool is empty, create a new connection
            conn = self._create_connection(collection_name)
            pool.append(conn)

        conn = pool[self._current_conn_index % len(pool)]
        self._current_conn_index += 1

        # Log query time
        end_time = time.time()
        self.log_query_time(start_time, end_time)

        return conn

    def log_query_time(self, start_time: float, end_time: float):
        """Log query execution time"""
        duration = end_time - start_time
        self._query_times.append(duration)
        if len(self._query_times) > 100:
            avg_time = sum(self._query_times) / len(self._query_times)
            print(f"Average query time: {avg_time:.2f}s")
            self._query_times = []

    def close_all_connections(self):
        """Close all Milvus connections"""
        self._connection_pool.clear()
        self._current_conn_index = 0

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
