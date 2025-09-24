from typing import Dict
import os
from pathlib import Path
from ibm_watsonx_ai.foundation_models.utils.enums import ModelTypes, DecodingMethods
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams
from dotenv import load_dotenv

# Load environment variables from .env file
current_dir = Path(__file__).resolve().parent
project_root = current_dir.parent.parent
env_path = project_root / ".env"
load_dotenv(dotenv_path=env_path)


class Settings:
    """Configuration settings for the Salesforce RAG application"""

    # Vector store settings
    PERSIST_DIRECTORY = os.getenv("PERSIST_DIRECTORY")

    # WatsonX API settings
    WATSONX_API_KEY = os.getenv("WATSONX_API_KEY")
    WATSONX_URL = os.getenv("WATSONX_URL")
    WATSONX_PROJECT_ID = os.getenv("WATSONX_PROJECT_ID")
    WATSONX_RERANK_MODELID = os.getenv("WATSONX_RERANK_MODELID")

    # Milvus settings
    MILVUS_ENABLED: str = os.getenv("MILVUS_ENABLED")
    MILVUS_USERNAME: str = os.getenv("MILVUS_USERNAME")
    MILVUS_APIKEY: str = os.getenv("MILVUS_APIKEY")
    MILVUS_URI: str = os.getenv("MILVUS_URI")
    MILVUS_DB_NAME: str = os.getenv("MILVUS_DB_NAME")

    # LangChain settings
    LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY")
    LANGCHAIN_TRACING_V2 = True
    LANGCHAIN_ENDPOINT = os.getenv("LANGCHAIN_ENDPOINT")
    LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT")

    # Model settings
    EMBEDDING_MODEL_ID = os.getenv("EMBEDDING_MODEL_ID")
    LLM_MODEL_ID = os.getenv("LLM_MODEL_ID")
    QUERY_MODEL_ID = os.getenv("QUERY_MODEL_ID")

    # Processing settings - LLM and Stream LLM
    MAX_TOKENS = os.getenv("MAX_TOKENS")  # For main LLM and stream LLM
    MIN_TOKENS = os.getenv("MIN_TOKENS")
    TEMPERATURE = float(os.getenv("TEMPERATURE", "0.0"))
    TOP_K = float(os.getenv("TOP_K", "50"))
    TOP_P = float(os.getenv("TOP_P", "1.0"))
    FETCH_K = int(os.getenv("FETCH_K", "10"))
    EF = int(os.getenv("EF", "10"))

    # Additional Controls
    REPETITION_PENALTY = 1.1  # Prevent repetitive text

    # Query LLM specific settings
    QUERY_MAX_TOKENS = 16000  # For query LLM
    QUERY_MIN_TOKENS = 1
    QUERY_TEMPERATURE = 0.0

    # Token window settings
    AVG_CHARS_PER_TOKEN = 4
    MAX_CACHE_SIZE = 1000
    MAX_PARALLEL_CHUNKS = 5

    def get_base_params(self) -> Dict:
        """Get base parameters for main LLM and stream LLM"""
        return {
            GenParams.DECODING_METHOD: DecodingMethods.GREEDY.value,
            GenParams.MAX_NEW_TOKENS: self.MAX_TOKENS,
            GenParams.MIN_NEW_TOKENS: self.MIN_TOKENS,
            GenParams.TEMPERATURE: self.TEMPERATURE,
            GenParams.TOP_K: self.TOP_K,
            GenParams.TOP_P: self.TOP_P,
            GenParams.REPETITION_PENALTY: self.REPETITION_PENALTY,
        }

    def get_gen_base_params(self) -> Dict:
        """Get base parameters for main LLM and stream LLM"""
        return {
            GenParams.DECODING_METHOD: DecodingMethods.SAMPLE.value,
            GenParams.MAX_NEW_TOKENS: self.MAX_TOKENS,
            GenParams.MIN_NEW_TOKENS: self.MIN_TOKENS,
            GenParams.TEMPERATURE: 0.5,
            GenParams.TOP_K: 30,
            GenParams.TOP_P: 0.85,
            GenParams.REPETITION_PENALTY: self.REPETITION_PENALTY,
        }

    def get_query_params(self) -> Dict:
        """Get parameters for query LLM"""
        return {
            GenParams.DECODING_METHOD: DecodingMethods.GREEDY.value,
            GenParams.MAX_NEW_TOKENS: self.QUERY_MAX_TOKENS,
            GenParams.MIN_NEW_TOKENS: self.QUERY_MIN_TOKENS,
            GenParams.TEMPERATURE: self.QUERY_TEMPERATURE,
            GenParams.TOP_K: self.TOP_K,
            GenParams.TOP_P: self.TOP_P,
        }

    def get_embeddings_config(self) -> Dict:
        """Get embeddings configuration"""
        return {
            "model_id": self.EMBEDDING_MODEL_ID,
            "url": self.WATSONX_URL,
            "apikey": self.WATSONX_API_KEY,
            "project_id": self.WATSONX_PROJECT_ID,
        }

    def get_llm_config(self) -> Dict:
        """Get main LLM configuration"""
        return {
            "model_id": self.LLM_MODEL_ID,
            "url": self.WATSONX_URL,
            "apikey": self.WATSONX_API_KEY,
            "project_id": self.WATSONX_PROJECT_ID,
            "params": self.get_base_params(),
        }

    def get_gen_llm_config(self) -> Dict:
        """Get main LLM configuration"""
        return {
            "model_id": self.LLM_MODEL_ID,
            "url": self.WATSONX_URL,
            "apikey": self.WATSONX_API_KEY,
            "project_id": self.WATSONX_PROJECT_ID,
            "streaming": True,
            "params": self.get_gen_base_params(),
        }

    def get_streaming_llm_config(self) -> Dict:
        """Get main LLM configuration"""
        return {
            "model_id": self.LLM_MODEL_ID,
            "url": self.WATSONX_URL,
            "apikey": self.WATSONX_API_KEY,
            "project_id": self.WATSONX_PROJECT_ID,
            "streaming": True,
            "params": self.get_base_params(),
        }

    def get_query_llm_config(self) -> Dict:
        """Get query LLM configuration"""
        return {
            "model_id": self.QUERY_MODEL_ID,
            "url": self.WATSONX_URL,
            "apikey": self.WATSONX_API_KEY,
            "project_id": self.WATSONX_PROJECT_ID,
            "params": self.get_query_params(),
        }


settings = Settings()
