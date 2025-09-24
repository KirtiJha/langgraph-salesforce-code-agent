# Fix for Pydantic validation issues
import os
import sys

# Import order matters for Pydantic compatibility
try:
    import pydantic
    # Import base classes first
    from langchain_core.language_models.base import BaseLanguageModel
    
    # Now import IBM Watsonx classes
    from langchain_ibm import WatsonxLLM, WatsonxEmbeddings, ChatWatsonx
    from ibm_watsonx_ai import Credentials, APIClient
    from ibm_watsonx_ai.foundation_models import Rerank
    from langchain_ibm import WatsonxRerank
    
    print("✅ Successfully imported Watsonx libraries")
        
except ImportError as e:
    print(f"Warning: Could not import Watsonx libraries: {e}")
    
from src.config.settings import settings


class LLMProvider:
    """Singleton class to provide LLM instances"""

    _instance = None
    _llm = None
    _stream_llm = None
    _query_llm = None
    _gen_llm = None
    _embeddings = None
    _api_client = None
    _reRank = None
    _current_model_id = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(LLMProvider, cls).__new__(cls)
            cls._instance._initialize()
        return cls._instance

    def _initialize(self):
        """Initialize LLM and embedding models with default settings"""

        # Initialize credentials and API client
        credentials = Credentials(
            url=settings.WATSONX_URL, api_key=settings.WATSONX_API_KEY
        )

        self._api_client = APIClient(
            credentials=credentials, project_id=settings.WATSONX_PROJECT_ID
        )

        self._reRank = WatsonxRerank(
            model_id=settings.WATSONX_RERANK_MODELID,
            url=settings.WATSONX_URL,
            project_id=settings.WATSONX_PROJECT_ID,
            apikey=settings.WATSONX_API_KEY,
        )

        # Initialize embeddings (this doesn't need to change)
        self._embeddings = WatsonxEmbeddings(**settings.get_embeddings_config())

        # Initialize with default model from settings
        self._current_model_id = settings.LLM_MODEL_ID
        self._initialize_llm_models(self._current_model_id)

    def _initialize_llm_models(self, model_id: str):
        """Initialize LLM models with specific model ID"""        
        # Get configurations with the specified model
        llm_config = settings.get_llm_config()
        streaming_config = settings.get_streaming_llm_config()
        query_config = settings.get_query_llm_config()  # This uses QUERY_MODEL_ID
        gen_config = settings.get_gen_llm_config()

        # Override model_id in configurations (except query_llm which should use QUERY_MODEL_ID)
        llm_config["model_id"] = model_id
        streaming_config["model_id"] = model_id
        # query_config already uses QUERY_MODEL_ID - don't override it
        gen_config["model_id"] = model_id

        # Initialize LLM instances
        self._llm = ChatWatsonx(**llm_config)
        self._stream_llm = ChatWatsonx(**streaming_config)
        self._query_llm = ChatWatsonx(**query_config)  # Always uses QUERY_MODEL_ID
        self._gen_llm = ChatWatsonx(**gen_config)

    def set_model(self, model_id: str):
        """Change the model for generation LLM instances (excludes query_llm which uses QUERY_MODEL_ID)"""
        if not model_id:
            print("⚠️ No model ID provided, keeping current model")
            return

        if model_id == self._current_model_id:
            print(f"ℹ️ Model {model_id} is already active")
            return

        try:
            print(f"🔄 Switching LLM model from {self._current_model_id} to {model_id}")
            print(f"📋 Note: query_llm will continue using QUERY_MODEL_ID from settings")
            self._current_model_id = model_id
            self._initialize_llm_models(model_id)
            print(f"✅ Successfully switched to model: {model_id}")
        except Exception as e:
            print(f"❌ Error switching to model {model_id}: {str(e)}")
            # Revert to previous model on error
            self._initialize_llm_models(self._current_model_id)
            raise Exception(f"Failed to switch to model {model_id}: {str(e)}")

    def get_current_model(self) -> str:
        """Get the currently active model ID for generation tasks"""
        return self._current_model_id

    def get_query_model(self) -> str:
        """Get the model ID used for query processing (fixed to QUERY_MODEL_ID)"""
        from src.config.settings import settings
        return settings.QUERY_MODEL_ID

    @property
    def api_client(self):
        """Get the API client instance"""
        return self._api_client

    @property
    def reRank(self):
        """Get the ReRanker instance"""
        return self._reRank

    @property
    def llm(self):
        """Get the main LLM instance"""
        return self._llm

    @property
    def query_llm(self):
        """Get the query-specific LLM instance"""
        return self._query_llm

    @property
    def stream_llm(self):
        """Get the streaming LLM instance"""
        return self._stream_llm

    @property
    def gen_llm(self):
        """Get the streaming LLM instance"""
        return self._gen_llm

    @property
    def embeddings(self):
        """Get the embeddings model instance"""
        return self._embeddings

    def list_available_models(self):
        """List all available models"""
        return self._api_client.foundation_models.TextModels.show()

    def list_available_embeddings(self):
        """List all available embedding models"""
        return self._api_client.foundation_models.EmbeddingModels.show()
