# tests/test_simple.py
import pytest


def test_mock_llm(mock_provider):
    """Simple test to verify mock LLM is working"""
    response = mock_provider.llm.invoke("test message")
    assert hasattr(response, "content")
    assert isinstance(response.content, str)


@pytest.mark.asyncio
async def test_mock_llm_async(mock_provider):
    """Test async functionality of mock LLM"""
    response = await mock_provider.llm.ainvoke("test message")
    assert hasattr(response, "content")
    assert isinstance(response.content, str)
