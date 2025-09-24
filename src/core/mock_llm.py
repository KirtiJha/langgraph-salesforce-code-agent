# src/core/mock_llm.py
from unittest.mock import MagicMock, AsyncMock


class MockMessage:
    def __init__(self, content: str):
        self.content = content


class MockServiceInstance:
    def __init__(self, *args, **kwargs):
        pass


class MockAPIClient:
    def __init__(self, *args, **kwargs):
        self.service_instance = MockServiceInstance()


class MockLLMProvider:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(MockLLMProvider, cls).__new__(cls)
            cls._instance._initialize()
        return cls._instance

    def _initialize(self):
        self._api_client = MockAPIClient()
        self._embeddings = MagicMock()
        self._llm = MagicMock()
        self._stream_llm = MagicMock()
        self._query_llm = MagicMock()

        # Set up basic responses
        def mock_invoke(messages):
            return MockMessage("Mock response")

        async def mock_ainvoke(messages):
            return MockMessage("Mock async response")

        self._llm.invoke = mock_invoke
        self._llm.ainvoke = AsyncMock(side_effect=mock_ainvoke)
        self._query_llm.invoke = mock_invoke
        self._query_llm.ainvoke = AsyncMock(side_effect=mock_ainvoke)

    @property
    def api_client(self):
        return self._api_client

    @property
    def llm(self):
        return self._llm

    @property
    def query_llm(self):
        return self._query_llm

    @property
    def stream_llm(self):
        return self._stream_llm

    @property
    def embeddings(self):
        return self._embeddings
