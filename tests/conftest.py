# tests/conftest.py
import os
import sys
from pathlib import Path

# Add the project root directory to Python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

import pytest
from unittest.mock import patch
from src.core.mock_llm import MockLLMProvider, MockAPIClient


@pytest.fixture(autouse=True)
def mock_llm_for_all():
    """Mock LLM provider and dependencies for all tests"""
    patches = [
        # Patch the core LLMProvider
        patch("src.core.llm.LLMProvider", MockLLMProvider),
        # Patch IBM Watson dependencies
        patch("ibm_watsonx_ai.client.APIClient", MockAPIClient),
    ]

    # Start all patches
    for p in patches:
        p.start()

    yield

    # Stop all patches
    for p in patches:
        p.stop()


@pytest.fixture(scope="function")
def mock_provider():
    """Fixture to get a mock provider instance"""
    return MockLLMProvider()
