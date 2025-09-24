# Performance & Monitoring

## Overview

This guide covers performance optimization, monitoring, alerting, and scalability strategies for the ISC-CodeConnect agent system in production environments.

## Table of Contents

- [Performance Optimization](#performance-optimization)
- [Monitoring & Observability](#monitoring--observability)
- [Alerting & Notifications](#alerting--notifications)
- [Scaling Strategies](#scaling-strategies)
- [Resource Management](#resource-management)
- [Load Testing](#load-testing)
- [Troubleshooting Performance Issues](#troubleshooting-performance-issues)
- [Production Metrics](#production-metrics)
- [Cost Optimization](#cost-optimization)

## Performance Optimization

### Application-Level Optimizations

#### Async Programming Best Practices

```python
import asyncio
import aiohttp
from typing import List, Dict, Any

class OptimizedAgent:
    def __init__(self):
        self.session = aiohttp.ClientSession()
        self.semaphore = asyncio.Semaphore(10)  # Limit concurrent requests

    async def process_batch_requests(self, requests: List[Dict]) -> List[Any]:
        """Process multiple requests concurrently with rate limiting"""
        async def process_single(request):
            async with self.semaphore:
                return await self._process_request(request)

        # Process all requests concurrently
        tasks = [process_single(req) for req in requests]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        return results

    async def _process_request(self, request: Dict) -> Any:
        # Implement request processing logic
        pass
```

#### Connection Pooling

```python
import asyncio
from asyncio import Queue
from contextlib import asynccontextmanager
from pymilvus import connections

class ConnectionPool:
    def __init__(self, max_connections: int = 20):
        self.max_connections = max_connections
        self.active_connections = 0
        self.pool: Queue = Queue(maxsize=max_connections)
        self._lock = asyncio.Lock()

    @asynccontextmanager
    async def get_connection(self):
        connection = None
        try:
            # Try to get existing connection
            try:
                connection = self.pool.get_nowait()
            except asyncio.QueueEmpty:
                # Create new connection if under limit
                async with self._lock:
                    if self.active_connections < self.max_connections:
                        connection = await self._create_connection()
                        self.active_connections += 1
                    else:
                        # Wait for available connection
                        connection = await self.pool.get()

            yield connection

        finally:
            if connection:
                await self.pool.put(connection)

    async def _create_connection(self):
        # Create new Milvus connection
        connections.connect(
            alias=f"conn_{self.active_connections}",
            host="milvus-host",
            port=19530
        )
        return f"conn_{self.active_connections}"

# Usage
pool = ConnectionPool(max_connections=15)

async def search_vectors(query_vector):
    async with pool.get_connection() as conn:
        # Use connection for vector search
        return search_results
```

#### Intelligent Caching

```python
import redis
import json
import hashlib
from functools import wraps
from typing import Optional, Any
import asyncio

class IntelligentCache:
    def __init__(self, redis_url: str = "redis://localhost:6379"):
        self.redis = redis.from_url(redis_url, decode_responses=True)
        self.stats = {"hits": 0, "misses": 0}

    def cache_result(self, ttl: int = 3600, key_prefix: str = ""):
        def decorator(func):
            @wraps(func)
            async def wrapper(*args, **kwargs):
                # Create unique cache key
                cache_key = self._generate_cache_key(
                    func.__name__, args, kwargs, key_prefix
                )

                # Try to get from cache
                cached_result = self.redis.get(cache_key)
                if cached_result:
                    self.stats["hits"] += 1
                    return json.loads(cached_result)

                # Execute function and cache result
                self.stats["misses"] += 1
                result = await func(*args, **kwargs)

                # Store in cache with TTL
                self.redis.setex(
                    cache_key,
                    ttl,
                    json.dumps(result, default=str)
                )

                return result
            return wrapper
        return decorator

    def _generate_cache_key(self, func_name: str, args, kwargs, prefix: str) -> str:
        key_data = f"{prefix}:{func_name}:{str(args)}:{str(kwargs)}"
        return hashlib.md5(key_data.encode()).hexdigest()

    def get_stats(self) -> dict:
        total = self.stats["hits"] + self.stats["misses"]
        hit_rate = self.stats["hits"] / total if total > 0 else 0
        return {
            "hit_rate": hit_rate,
            "total_requests": total,
            **self.stats
        }

# Usage
cache = IntelligentCache()

@cache.cache_result(ttl=1800, key_prefix="code_gen")
async def generate_code(prompt: str, language: str):
    # Expensive code generation
    return await expensive_generation(prompt, language)

@cache.cache_result(ttl=3600, key_prefix="vector_search")
async def search_similar_code(query: str, limit: int = 5):
    # Expensive vector search
    return await vector_search(query, limit)
```

### Database Optimizations

#### Milvus Performance Tuning

```python
from pymilvus import Collection, utility, Index

class OptimizedMilvusClient:
    def __init__(self, collection_name: str):
        self.collection = Collection(collection_name)
        self._optimize_collection()

    def _optimize_collection(self):
        """Optimize collection for performance"""
        # Create optimized index
        index_params = {
            "index_type": "HNSW",  # Best for high-recall scenarios
            "metric_type": "COSINE",
            "params": {
                "M": 16,  # Number of connections
                "efConstruction": 200  # Size of dynamic candidate list
            }
        }

        # Create index if not exists
        if not self.collection.has_index():
            self.collection.create_index(
                field_name="embedding",
                index_params=index_params
            )

        # Load collection into memory for better performance
        self.collection.load()

    async def optimized_search(self, query_vectors, top_k: int = 5):
        """Optimized vector search with proper parameters"""
        search_params = {
            "metric_type": "COSINE",
            "offset": 0,
            "ignore_growing": False,
            "params": {
                "ef": 64,  # Size of search list (higher = more accurate but slower)
                "nprobe": 10  # Number of clusters to search
            }
        }

        return self.collection.search(
            data=query_vectors,
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            output_fields=["text", "metadata", "language"]
        )

    def get_collection_stats(self):
        """Get collection performance statistics"""
        stats = utility.get_query_segment_info(self.collection.name)
        return {
            "num_entities": self.collection.num_entities,
            "segments": len(stats),
            "indexed": any(seg.index_name for seg in stats),
            "memory_size": sum(seg.mem_size for seg in stats)
        }
```

#### Query Optimization

```python
from typing import List, Dict
import asyncio

class QueryOptimizer:
    def __init__(self, milvus_client):
        self.client = milvus_client
        self.query_cache = {}

    async def batch_search(self, queries: List[str], batch_size: int = 10):
        """Process multiple queries in optimized batches"""
        results = []

        for i in range(0, len(queries), batch_size):
            batch = queries[i:i + batch_size]

            # Convert to embeddings in batch
            embeddings = await self._batch_embed(batch)

            # Search vectors in batch
            search_results = await self.client.optimized_search(embeddings)

            results.extend(search_results)

        return results

    async def _batch_embed(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts efficiently"""
        # Implement batched embedding generation
        # This should use your embedding model's batch processing
        pass

    def create_composite_query(self, filters: Dict) -> str:
        """Create optimized Milvus expression for filtering"""
        conditions = []

        if "language" in filters:
            conditions.append(f"language == '{filters['language']}'")

        if "min_score" in filters:
            conditions.append(f"score >= {filters['min_score']}")

        if "tags" in filters:
            tag_conditions = [f"tags like '%{tag}%'" for tag in filters["tags"]]
            conditions.append(f"({' or '.join(tag_conditions)})")

        return " and ".join(conditions) if conditions else ""
```

## Monitoring & Observability

### Application Metrics

```python
import time
import psutil
from prometheus_client import Counter, Histogram, Gauge, CollectorRegistry
from functools import wraps

# Initialize metrics
REGISTRY = CollectorRegistry()

REQUEST_COUNT = Counter(
    'requests_total',
    'Total number of requests',
    ['method', 'endpoint', 'status'],
    registry=REGISTRY
)

REQUEST_DURATION = Histogram(
    'request_duration_seconds',
    'Request duration in seconds',
    ['endpoint'],
    registry=REGISTRY
)

ACTIVE_CONNECTIONS = Gauge(
    'active_connections',
    'Number of active connections',
    registry=REGISTRY
)

MEMORY_USAGE = Gauge(
    'memory_usage_bytes',
    'Memory usage in bytes',
    registry=REGISTRY
)

CACHE_HIT_RATE = Gauge(
    'cache_hit_rate',
    'Cache hit rate',
    registry=REGISTRY
)

class MetricsCollector:
    def __init__(self):
        self.start_time = time.time()

    def record_request(self, method: str, endpoint: str, status: int, duration: float):
        REQUEST_COUNT.labels(method=method, endpoint=endpoint, status=status).inc()
        REQUEST_DURATION.labels(endpoint=endpoint).observe(duration)

    def update_system_metrics(self):
        """Update system-level metrics"""
        process = psutil.Process()

        # Memory usage
        memory_info = process.memory_info()
        MEMORY_USAGE.set(memory_info.rss)

        # Connection count (example)
        # ACTIVE_CONNECTIONS.set(get_active_connection_count())

    def metrics_middleware(self, func):
        """Decorator to automatically track metrics"""
        @wraps(func)
        async def wrapper(*args, **kwargs):
            start_time = time.time()
            status = 200

            try:
                result = await func(*args, **kwargs)
                return result
            except Exception as e:
                status = 500
                raise
            finally:
                duration = time.time() - start_time
                self.record_request(
                    method="POST",  # Or extract from request
                    endpoint=func.__name__,
                    status=status,
                    duration=duration
                )

        return wrapper

# Usage
metrics = MetricsCollector()

@metrics.metrics_middleware
async def generate_code(request):
    # Your code generation logic
    pass
```

### Health Monitoring

```python
import asyncio
from datetime import datetime
from typing import Dict, Any
from enum import Enum

class HealthStatus(Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"

class HealthChecker:
    def __init__(self):
        self.checks = {}
        self.last_check_time = None

    async def comprehensive_health_check(self) -> Dict[str, Any]:
        """Run all health checks and return comprehensive status"""
        self.last_check_time = datetime.utcnow()

        checks = await asyncio.gather(
            self._check_database_health(),
            self._check_api_health(),
            self._check_memory_health(),
            self._check_disk_health(),
            return_exceptions=True
        )

        results = {
            "timestamp": self.last_check_time.isoformat(),
            "overall_status": HealthStatus.HEALTHY.value,
            "checks": {
                "database": checks[0],
                "api": checks[1],
                "memory": checks[2],
                "disk": checks[3]
            }
        }

        # Determine overall status
        if any(check.get("status") == HealthStatus.UNHEALTHY.value for check in results["checks"].values()):
            results["overall_status"] = HealthStatus.UNHEALTHY.value
        elif any(check.get("status") == HealthStatus.DEGRADED.value for check in results["checks"].values()):
            results["overall_status"] = HealthStatus.DEGRADED.value

        return results

    async def _check_database_health(self) -> Dict[str, Any]:
        """Check Milvus database connectivity and performance"""
        try:
            start_time = time.time()

            # Test connection
            from pymilvus import utility, connections
            if not utility.get_connection().is_connected:
                connections.connect()

            # Test basic query
            collections = utility.list_collections()

            response_time = time.time() - start_time

            status = HealthStatus.HEALTHY.value
            if response_time > 5.0:  # 5 second threshold
                status = HealthStatus.DEGRADED.value

            return {
                "status": status,
                "response_time": response_time,
                "collections_count": len(collections),
                "details": "Database connection successful"
            }

        except Exception as e:
            return {
                "status": HealthStatus.UNHEALTHY.value,
                "error": str(e),
                "details": "Database connection failed"
            }

    async def _check_api_health(self) -> Dict[str, Any]:
        """Check external API connectivity"""
        try:
            # Test WatsonX API connectivity
            # This should be implemented based on your API client

            return {
                "status": HealthStatus.HEALTHY.value,
                "details": "API connectivity confirmed"
            }

        except Exception as e:
            return {
                "status": HealthStatus.UNHEALTHY.value,
                "error": str(e),
                "details": "API connectivity failed"
            }

    async def _check_memory_health(self) -> Dict[str, Any]:
        """Check memory usage"""
        try:
            process = psutil.Process()
            memory_percent = process.memory_percent()

            status = HealthStatus.HEALTHY.value
            if memory_percent > 90:
                status = HealthStatus.UNHEALTHY.value
            elif memory_percent > 70:
                status = HealthStatus.DEGRADED.value

            return {
                "status": status,
                "memory_percent": memory_percent,
                "details": f"Memory usage: {memory_percent:.1f}%"
            }

        except Exception as e:
            return {
                "status": HealthStatus.UNHEALTHY.value,
                "error": str(e)
            }

    async def _check_disk_health(self) -> Dict[str, Any]:
        """Check disk usage"""
        try:
            disk_usage = psutil.disk_usage('/')
            percent_used = (disk_usage.used / disk_usage.total) * 100

            status = HealthStatus.HEALTHY.value
            if percent_used > 95:
                status = HealthStatus.UNHEALTHY.value
            elif percent_used > 85:
                status = HealthStatus.DEGRADED.value

            return {
                "status": status,
                "disk_percent": percent_used,
                "details": f"Disk usage: {percent_used:.1f}%"
            }

        except Exception as e:
            return {
                "status": HealthStatus.UNHEALTHY.value,
                "error": str(e)
            }
```

### Logging Strategy

```python
import logging
import json
from datetime import datetime
from typing import Dict, Any

class StructuredLogger:
    def __init__(self, name: str, level: int = logging.INFO):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)

        # Create structured formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)

        # File handler
        file_handler = logging.FileHandler('app.log')
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)

    def log_structured(self, level: str, message: str, **kwargs):
        """Log structured data as JSON"""
        log_data = {
            "timestamp": datetime.utcnow().isoformat(),
            "message": message,
            **kwargs
        }

        getattr(self.logger, level)(json.dumps(log_data))

    def log_request(self, method: str, endpoint: str, duration: float, status: int, **kwargs):
        """Log HTTP request details"""
        self.log_structured(
            "info",
            "HTTP Request",
            method=method,
            endpoint=endpoint,
            duration=duration,
            status=status,
            **kwargs
        )

    def log_error(self, error: Exception, context: Dict[str, Any] = None):
        """Log error with context"""
        self.log_structured(
            "error",
            "Application Error",
            error_type=type(error).__name__,
            error_message=str(error),
            context=context or {}
        )

# Usage
logger = StructuredLogger("isc-code-connect")

# In your request handlers
@app.middleware("http")
async def logging_middleware(request: Request, call_next):
    start_time = time.time()

    response = await call_next(request)

    duration = time.time() - start_time
    logger.log_request(
        method=request.method,
        endpoint=str(request.url),
        duration=duration,
        status=response.status_code,
        user_agent=request.headers.get("user-agent", ""),
        client_ip=request.client.host
    )

    return response
```

## Alerting & Notifications

### Alert Configuration

```python
import smtplib
import asyncio
from email.mime.text import MIMEText
from typing import List, Dict, Any
from enum import Enum

class AlertSeverity(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

class AlertManager:
    def __init__(self, smtp_config: Dict[str, str]):
        self.smtp_config = smtp_config
        self.alert_history = []
        self.alert_rules = {}

    def add_alert_rule(self, name: str, condition: callable, severity: AlertSeverity, cooldown: int = 300):
        """Add an alerting rule"""
        self.alert_rules[name] = {
            "condition": condition,
            "severity": severity,
            "cooldown": cooldown,
            "last_triggered": 0
        }

    async def check_alerts(self, metrics: Dict[str, Any]):
        """Check all alert rules against current metrics"""
        current_time = time.time()

        for rule_name, rule in self.alert_rules.items():
            if rule["condition"](metrics):
                # Check cooldown
                if current_time - rule["last_triggered"] > rule["cooldown"]:
                    await self._trigger_alert(rule_name, rule["severity"], metrics)
                    rule["last_triggered"] = current_time

    async def _trigger_alert(self, rule_name: str, severity: AlertSeverity, metrics: Dict[str, Any]):
        """Trigger an alert"""
        alert = {
            "rule": rule_name,
            "severity": severity.value,
            "timestamp": datetime.utcnow().isoformat(),
            "metrics": metrics
        }

        self.alert_history.append(alert)

        # Send notifications based on severity
        if severity in [AlertSeverity.HIGH, AlertSeverity.CRITICAL]:
            await self._send_email_alert(alert)

        # Log the alert
        logger.log_structured(
            "warning" if severity == AlertSeverity.LOW else "error",
            f"Alert triggered: {rule_name}",
            **alert
        )

    async def _send_email_alert(self, alert: Dict[str, Any]):
        """Send email notification for high/critical alerts"""
        try:
            msg = MIMEText(f"""
            Alert: {alert['rule']}
            Severity: {alert['severity']}
            Time: {alert['timestamp']}

            Metrics:
            {json.dumps(alert['metrics'], indent=2)}
            """)

            msg['Subject'] = f"ISC-CodeConnect Alert: {alert['rule']}"
            msg['From'] = self.smtp_config['from']
            msg['To'] = self.smtp_config['to']

            with smtplib.SMTP(self.smtp_config['host'], self.smtp_config['port']) as server:
                if self.smtp_config.get('use_tls'):
                    server.starttls()
                if self.smtp_config.get('username'):
                    server.login(self.smtp_config['username'], self.smtp_config['password'])
                server.send_message(msg)

        except Exception as e:
            logger.log_error(e, {"context": "Failed to send email alert"})

# Example alert rules
alert_manager = AlertManager({
    "host": "smtp.gmail.com",
    "port": 587,
    "use_tls": True,
    "username": "alerts@yourcompany.com",
    "password": "your-password",
    "from": "alerts@yourcompany.com",
    "to": "admin@yourcompany.com"
})

# Add alert rules
alert_manager.add_alert_rule(
    "high_error_rate",
    lambda m: m.get("error_rate", 0) > 0.05,  # 5% error rate
    AlertSeverity.HIGH,
    cooldown=600  # 10 minute cooldown
)

alert_manager.add_alert_rule(
    "high_memory_usage",
    lambda m: m.get("memory_percent", 0) > 85,
    AlertSeverity.MEDIUM,
    cooldown=300
)

alert_manager.add_alert_rule(
    "database_down",
    lambda m: m.get("database_status") != "healthy",
    AlertSeverity.CRITICAL,
    cooldown=60  # 1 minute cooldown for critical alerts
)
```

### Slack Integration

````python
import aiohttp
import json

class SlackNotifier:
    def __init__(self, webhook_url: str):
        self.webhook_url = webhook_url

    async def send_alert(self, alert: Dict[str, Any]):
        """Send alert to Slack channel"""
        color_map = {
            "low": "#36a64f",      # Green
            "medium": "#ff9500",   # Orange
            "high": "#ff0000",     # Red
            "critical": "#8B0000"  # Dark Red
        }

        message = {
            "attachments": [{
                "color": color_map.get(alert["severity"], "#808080"),
                "title": f"🚨 {alert['rule']}",
                "fields": [
                    {
                        "title": "Severity",
                        "value": alert["severity"].upper(),
                        "short": True
                    },
                    {
                        "title": "Time",
                        "value": alert["timestamp"],
                        "short": True
                    },
                    {
                        "title": "Metrics",
                        "value": f"```{json.dumps(alert['metrics'], indent=2)}```",
                        "short": False
                    }
                ],
                "footer": "ISC-CodeConnect Monitoring",
                "ts": int(time.time())
            }]
        }

        async with aiohttp.ClientSession() as session:
            async with session.post(self.webhook_url, json=message) as response:
                if response.status != 200:
                    logger.log_error(
                        Exception(f"Failed to send Slack notification: {response.status}"),
                        {"alert": alert}
                    )
````

## Scaling Strategies

### Horizontal Scaling

```yaml
# kubernetes-deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: isc-code-connect
spec:
  replicas: 3
  selector:
    matchLabels:
      app: isc-code-connect
  template:
    metadata:
      labels:
        app: isc-code-connect
    spec:
      containers:
        - name: app
          image: isc-code-connect:latest
          ports:
            - containerPort: 8000
          resources:
            requests:
              memory: "512Mi"
              cpu: "250m"
            limits:
              memory: "1Gi"
              cpu: "500m"
          env:
            - name: WORKERS
              value: "4"
            - name: REDIS_URL
              value: "redis://redis-service:6379"
          livenessProbe:
            httpGet:
              path: /health
              port: 8000
            initialDelaySeconds: 30
            periodSeconds: 10
          readinessProbe:
            httpGet:
              path: /ready
              port: 8000
            initialDelaySeconds: 5
            periodSeconds: 5

---
apiVersion: v1
kind: Service
metadata:
  name: isc-code-connect-service
spec:
  selector:
    app: isc-code-connect
  ports:
    - port: 80
      targetPort: 8000
  type: LoadBalancer

---
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: isc-code-connect-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: isc-code-connect
  minReplicas: 2
  maxReplicas: 10
  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 70
    - type: Resource
      resource:
        name: memory
        target:
          type: Utilization
          averageUtilization: 80
```

### Load Balancing Configuration

```nginx
# nginx-load-balancer.conf
upstream isc_code_connect {
    least_conn;  # Use least connections algorithm
    server app1:8000 weight=1 max_fails=3 fail_timeout=30s;
    server app2:8000 weight=1 max_fails=3 fail_timeout=30s;
    server app3:8000 weight=1 max_fails=3 fail_timeout=30s;

    # Health check
    keepalive 32;
}

server {
    listen 80;
    server_name your-domain.com;

    # Rate limiting
    limit_req_zone $binary_remote_addr zone=api:10m rate=10r/s;

    location / {
        limit_req zone=api burst=20 nodelay;

        proxy_pass http://isc_code_connect;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # Timeouts
        proxy_connect_timeout 5s;
        proxy_send_timeout 60s;
        proxy_read_timeout 60s;

        # Health check
        proxy_next_upstream error timeout invalid_header http_500 http_502 http_503;
    }

    # Health check endpoint
    location /health {
        access_log off;
        proxy_pass http://isc_code_connect;
    }
}
```

## Load Testing

### Performance Testing Scripts

```python
import asyncio
import aiohttp
import time
import statistics
from typing import List, Dict

class LoadTester:
    def __init__(self, base_url: str, auth_token: str = None):
        self.base_url = base_url
        self.auth_token = auth_token
        self.results = []

    async def run_load_test(self,
                           endpoint: str,
                           payload: Dict,
                           concurrent_users: int = 10,
                           requests_per_user: int = 10,
                           ramp_up_time: int = 5):
        """Run comprehensive load test"""

        print(f"Starting load test: {concurrent_users} users, {requests_per_user} requests each")

        # Create semaphore to control concurrency
        semaphore = asyncio.Semaphore(concurrent_users)

        # Calculate delay between user starts
        user_delay = ramp_up_time / concurrent_users if concurrent_users > 1 else 0

        tasks = []
        for user_id in range(concurrent_users):
            task = asyncio.create_task(
                self._simulate_user(semaphore, user_id, endpoint, payload, requests_per_user)
            )
            tasks.append(task)

            # Ramp up delay
            if user_delay > 0:
                await asyncio.sleep(user_delay)

        # Wait for all users to complete
        await asyncio.gather(*tasks)

        # Analyze results
        return self._analyze_results()

    async def _simulate_user(self,
                            semaphore: asyncio.Semaphore,
                            user_id: int,
                            endpoint: str,
                            payload: Dict,
                            num_requests: int):
        """Simulate a single user making multiple requests"""

        async with semaphore:
            async with aiohttp.ClientSession() as session:
                for request_id in range(num_requests):
                    start_time = time.time()

                    try:
                        headers = {"Content-Type": "application/json"}
                        if self.auth_token:
                            headers["Authorization"] = f"Bearer {self.auth_token}"

                        async with session.post(
                            f"{self.base_url}{endpoint}",
                            json=payload,
                            headers=headers,
                            timeout=aiohttp.ClientTimeout(total=60)
                        ) as response:

                            response_time = time.time() - start_time
                            response_data = await response.text()

                            result = {
                                "user_id": user_id,
                                "request_id": request_id,
                                "status_code": response.status,
                                "response_time": response_time,
                                "response_size": len(response_data),
                                "success": 200 <= response.status < 300,
                                "timestamp": time.time()
                            }

                            self.results.append(result)

                    except Exception as e:
                        response_time = time.time() - start_time
                        result = {
                            "user_id": user_id,
                            "request_id": request_id,
                            "status_code": 0,
                            "response_time": response_time,
                            "response_size": 0,
                            "success": False,
                            "error": str(e),
                            "timestamp": time.time()
                        }
                        self.results.append(result)

    def _analyze_results(self) -> Dict:
        """Analyze load test results"""
        if not self.results:
            return {"error": "No results to analyze"}

        successful_requests = [r for r in self.results if r["success"]]
        failed_requests = [r for r in self.results if not r["success"]]

        response_times = [r["response_time"] for r in successful_requests]

        total_requests = len(self.results)
        success_rate = len(successful_requests) / total_requests if total_requests > 0 else 0

        analysis = {
            "summary": {
                "total_requests": total_requests,
                "successful_requests": len(successful_requests),
                "failed_requests": len(failed_requests),
                "success_rate": success_rate,
                "test_duration": max(r["timestamp"] for r in self.results) - min(r["timestamp"] for r in self.results)
            },
            "response_times": {
                "min": min(response_times) if response_times else 0,
                "max": max(response_times) if response_times else 0,
                "average": statistics.mean(response_times) if response_times else 0,
                "median": statistics.median(response_times) if response_times else 0,
                "p95": self._percentile(response_times, 95) if response_times else 0,
                "p99": self._percentile(response_times, 99) if response_times else 0
            },
            "throughput": {
                "requests_per_second": len(successful_requests) / (max(r["timestamp"] for r in self.results) - min(r["timestamp"] for r in self.results)) if self.results else 0
            },
            "errors": {}
        }

        # Analyze error types
        for result in failed_requests:
            error_type = result.get("error", f"HTTP {result['status_code']}")
            analysis["errors"][error_type] = analysis["errors"].get(error_type, 0) + 1

        return analysis

    def _percentile(self, data: List[float], percentile: int) -> float:
        """Calculate percentile of a dataset"""
        if not data:
            return 0
        sorted_data = sorted(data)
        index = (percentile / 100) * (len(sorted_data) - 1)
        if index.is_integer():
            return sorted_data[int(index)]
        else:
            lower = sorted_data[int(index)]
            upper = sorted_data[int(index) + 1]
            return lower + (upper - lower) * (index - int(index))

# Usage example
async def run_performance_test():
    tester = LoadTester("http://localhost:8000", auth_token="your-token")

    test_payload = {
        "prompt": "Create a simple Apex trigger",
        "language": "apex",
        "context": "test context"
    }

    results = await tester.run_load_test(
        endpoint="/generate",
        payload=test_payload,
        concurrent_users=20,
        requests_per_user=5,
        ramp_up_time=10
    )

    print("Load Test Results:")
    print(json.dumps(results, indent=2))

# Run the test
if __name__ == "__main__":
    asyncio.run(run_performance_test())
```

## Cost Optimization

### Resource Usage Optimization

```python
class ResourceOptimizer:
    def __init__(self):
        self.usage_stats = {}
        self.optimization_rules = []

    def track_resource_usage(self, operation: str, resources: Dict[str, float]):
        """Track resource usage for different operations"""
        if operation not in self.usage_stats:
            self.usage_stats[operation] = []

        self.usage_stats[operation].append({
            "timestamp": time.time(),
            "cpu_percent": resources.get("cpu_percent", 0),
            "memory_mb": resources.get("memory_mb", 0),
            "api_calls": resources.get("api_calls", 0),
            "vector_searches": resources.get("vector_searches", 0)
        })

    def analyze_cost_patterns(self) -> Dict[str, Any]:
        """Analyze resource usage patterns and suggest optimizations"""
        analysis = {}

        for operation, stats in self.usage_stats.items():
            if not stats:
                continue

            avg_cpu = statistics.mean(s["cpu_percent"] for s in stats)
            avg_memory = statistics.mean(s["memory_mb"] for s in stats)
            avg_api_calls = statistics.mean(s["api_calls"] for s in stats)

            analysis[operation] = {
                "average_cpu": avg_cpu,
                "average_memory": avg_memory,
                "average_api_calls": avg_api_calls,
                "total_executions": len(stats),
                "optimization_suggestions": self._get_optimization_suggestions(
                    operation, avg_cpu, avg_memory, avg_api_calls
                )
            }

        return analysis

    def _get_optimization_suggestions(self, operation: str, cpu: float, memory: float, api_calls: float) -> List[str]:
        """Generate optimization suggestions based on usage patterns"""
        suggestions = []

        if cpu > 80:
            suggestions.append("Consider optimizing CPU-intensive operations or scaling horizontally")

        if memory > 1000:  # 1GB
            suggestions.append("High memory usage detected - consider caching optimization or data chunking")

        if api_calls > 10:
            suggestions.append("High API usage - implement request batching or caching")

        return suggestions

# Usage in your application
optimizer = ResourceOptimizer()

@metrics.metrics_middleware
async def generate_code_with_tracking(request):
    start_cpu = psutil.cpu_percent()
    start_memory = psutil.Process().memory_info().rss / 1024 / 1024
    api_calls_count = 0

    try:
        result = await generate_code(request)
        api_calls_count = 1  # Track actual API calls

    finally:
        end_cpu = psutil.cpu_percent()
        end_memory = psutil.Process().memory_info().rss / 1024 / 1024

        optimizer.track_resource_usage("code_generation", {
            "cpu_percent": (start_cpu + end_cpu) / 2,
            "memory_mb": end_memory,
            "api_calls": api_calls_count
        })

    return result
```

## Related Documentation

- [🏠 Home](wiki-Home.md) - Wiki overview
- [🔒 Security & Best Practices](wiki-Security-and-Best-Practices.md) - Security configuration
- [🏗️ Architecture Deep Dive](wiki-Architecture-Deep-Dive.md) - System architecture
- [🔧 Development Guide](wiki-Development-Guide.md) - Development workflow
- [❓ FAQ & Troubleshooting](wiki-FAQ-and-Troubleshooting.md) - Common issues
- [🤝 Contributing](wiki-Contributing.md) - Contribution guidelines

## Quick Reference

### Performance Commands

```bash
# Monitor system resources
htop
iostat -x 1
vmstat 1

# Monitor application
curl http://localhost:8000/metrics
curl http://localhost:8000/health

# Load testing
ab -n 1000 -c 10 http://localhost:8000/generate
wrk -t12 -c400 -d30s http://localhost:8000/

# Database performance
# Milvus metrics endpoint
curl http://localhost:9091/metrics
```

### Performance Targets

- **Response Time**: < 2 seconds for 95% of requests
- **Throughput**: > 100 requests per second
- **Availability**: 99.9% uptime
- **Error Rate**: < 1% of requests
- **Memory Usage**: < 80% of available memory
- **CPU Usage**: < 70% average utilization

---

_Last updated: [Current Date]_  
_For performance optimization support, contact the development team._
