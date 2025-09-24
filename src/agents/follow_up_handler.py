import sys
from typing import Dict, List, Optional
from dataclasses import dataclass
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_community.document_compressors.flashrank_rerank import FlashrankRerank
from langchain.retrievers import ContextualCompressionRetriever
import json
from src.utils.logging import log_agent_step
from src.core.llm import LLMProvider
from src.core.types import AgentState
from src.utils.code_utils import process_document_metadata
import re
from langchain_milvus import Milvus
from langchain_ibm import WatsonxRerank
from src.config.settings import settings

llm_provider = LLMProvider()
llm = llm_provider.llm
query_llm = llm_provider.query_llm
embeddings = llm_provider.embeddings


@dataclass
class FollowUpContext:
    """Context container for follow-up processing"""

    original_query: str
    conversation_history: List[dict]
    last_analysis: Optional[Dict] = None


class FollowUpRetriever:
    """Direct retrieval handler for follow-up queries using ChromaDB with FlashrankRerank"""

    def __init__(self, vectorstores: Dict[str, Milvus]):
        """
        Initialize the retriever with ChromaDB vectorstores

        Args:
            vectorstores: Dictionary mapping collection names to Chroma instances
        """
        self.vectorstores = vectorstores
        # Initialize reranker
        self.compressor = FlashrankRerank(
            top_n=3,
            score_threshold=0.65,
        )
        FlashrankRerank.model_rebuild()

        self.wx_rerank = WatsonxRerank(
            model_id=settings.WATSONX_RERANK_MODELID,
            url=settings.WATSONX_URL,
            project_id=settings.WATSONX_PROJECT_ID,
            apikey=settings.WATSONX_API_KEY,
        )

    async def retrieve_relevant_chunks(
        self, query: str, collection_names: List[str], k: int = sys.maxsize
    ) -> Dict[str, List[Document]]:
        """
        Retrieve and rerank relevant chunks from specified ChromaDB collections

        Args:
            query: The search query
            collection_names: List of collection names to search in
            k: Number of initial results to retrieve per collection

        Returns:
            Dictionary mapping collection names to lists of retrieved documents
        """
        results = {}
        for collection in collection_names:
            if collection in self.vectorstores:
                try:
                    # Get base retriever with MMR
                    base_retriever = self.vectorstores[collection].as_retriever(
                        search_type="mmr",
                        search_kwargs={"k": k, "fetch_k": settings.FETCH_K, "param": {"ef":settings.EF}, "lambda_mult": 0.7},
                    )

                    # Create compression retriever
                    compression_retriever = ContextualCompressionRetriever(
                        base_compressor=self.compressor, base_retriever=base_retriever
                    )

                    # Get reranked chunks
                    chunks = await compression_retriever.ainvoke(query)

                    if chunks:
                        results[collection] = chunks

                except Exception as e:
                    log_agent_step(
                        "Follow-up Retriever",
                        f"Error retrieving from {collection}: {str(e)}",
                    )
        return results


def _determine_collections(analysis: Dict) -> List[str]:
    """Determine which collections to query based on analysis"""
    collections = []

    # Enhanced LWC collection handling
    if analysis.get("is_lwc"):
        collections.extend(["lwc_js_code", "lwc_html_code"])
        if analysis.get("is_jest_test"):
            collections.append("lwc_test_code")
            # Include base component code for test context
            if analysis.get("operation_type") in ["create", "modify"]:
                collections.extend(["lwc_js_code", "lwc_html_code"])

    # Existing Apex collections handling
    elif analysis.get("is_apex"):
        collections.append("apex_code")
        if analysis.get("is_test_class"):
            collections.append("apex_test_code")

    # Enhanced modification context handling
    if analysis.get("operation_type") == "modify":
        modification_context = analysis.get("modification_context", {})
        target_type = modification_context.get("target_code_type")

        if target_type == "both":
            if analysis.get("is_lwc"):
                collections.extend(["lwc_js_code", "lwc_html_code", "lwc_test_code"])
            elif analysis.get("is_apex"):
                collections.extend(["apex_code", "apex_test_code"])
        elif target_type == "test":
            if analysis.get("is_lwc"):
                collections.append("lwc_test_code")
            elif analysis.get("is_apex"):
                collections.append("apex_test_code")

    return list(set(collections))


FOLLOWUP_CONTEXT_PROMPT = """You are a Salesforce technical context analyzer. Given the conversation history and a new question, analyze if it's a follow-up question and enhance it to be self-contained and technically precise.

Important Rules:

1. Query Type Classification:
   - QUERY: Information requests (e.g., "How does X work?", "What is Y?")
   - MODIFY: Explicit modification requests
   - CREATE: New component/test creation requests

2. Follow-up Classification Rules:
   - Must reference previous conversation or code explicitly
   - References can be through demonstratives ("this class", "that method")
   - Component names mentioned in history are considered references
   - Technical terms from previous responses indicate follow-up context

3. Context Preservation Rules:
   - component_name: Preserve from history if referenced
   - is_lwc/is_apex: Based on technical context
   - is_test_class: True for test-related queries
   - is_jest_test: True for LWC test queries
   - operation_type: Based on query intent (create/modify/query)

4. Modification Context Rules:
   ONLY include modification_context when operation_type is "modify" in preserve_context:
   {
     "refers_to_previous_code": boolean,
     "target_code_type": "main" | "test" | "both",
     "operation_type": "modify"
   }

5. Test Context Rules:
   - Detect test contexts without assuming modification
   - Preserve test class names from history
   - Handle both Apex and Jest test scenarios
   - Don't mix test analysis with modification unless explicitly requested

IMPORTANT: You must ONLY return a JSON object with no additional text, markdown, or explanations.

Required JSON format:
{
    "is_followup": boolean,
    "enhanced_query": "complete technical question",
    "preserve_context": {
        "component_name": string | null,
        "is_lwc": boolean,
        "is_apex": boolean,
        "is_test_class": boolean,
        "is_jest_test": boolean,
        "operation_type": "create" | "modify" | "query"
    },
    "modification_context": {    // ONLY include for operation_type "modify" in preserve_context
        "refers_to_previous_code": boolean,
        "target_code_type": "main" | "test" | "both",
        "operation_type": "modify"
    }
}

Example Scenarios:

1. Information Query About Previous Test:
{
    "is_followup": true,
    "enhanced_query": "Explain how TestClass validates data processing",
    "preserve_context": {
        "component_name": "TestClass",
        "is_lwc": false,
        "is_apex": true,
        "is_test_class": true,
        "is_jest_test": false,
        "operation_type": "query"
    }
}

2. Modification Request:
{
    "is_followup": true,
    "enhanced_query": "Add error handling to the process method",
    "preserve_context": {
        "component_name": "ProcessClass",
        "is_lwc": false,
        "is_apex": true,
        "is_test_class": false,
        "is_jest_test": false,
        "operation_type": "modify"
    },
    "modification_context": {
        "refers_to_previous_code": true,
        "target_code_type": "main",
        "operation_type": "modify"
    }
}

3. New Implementation Request:
{
    "is_followup": false,
    "enhanced_query": "Create a new test class for AccountHandler",
    "preserve_context": {
        "component_name": "AccountHandler",
        "is_lwc": false,
        "is_apex": true,
        "is_test_class": true,
        "is_jest_test": false,
        "operation_type": "create"
    }
}"""


async def process_followup(
    state: AgentState, query: str, retriever: Optional[FollowUpRetriever] = None
) -> str:
    """Process potential follow-up questions using conversation history"""
    log_agent_step("Follow-up Handler", "Processing potential follow-up question...")

    try:
        # Extract history and create context
        chat_history = _extract_conversation_history(state)
        context = FollowUpContext(
            original_query=query,
            conversation_history=chat_history,
            last_analysis=state.get("analysis", {}),
        )

        # Analyze follow-up context
        followup_analysis = await _analyze_followup_context(context)
        # Store component name in separate state if present
        if followup_analysis.get("preserve_context", {}).get("component_name"):
            state["followup_component_name"] = followup_analysis["preserve_context"][
                "component_name"
            ]
            log_agent_step(
                "Follow-up Handler",
                f"Stored component name: {state['followup_component_name']}",
            )

        if followup_analysis.get("is_followup", False):
            # Update AgentState analysis
            preserved_context = followup_analysis.get("preserve_context", {})
            modification_context = followup_analysis.get("modification_context", {})

            if preserved_context or modification_context:
                new_analysis = {**(state.get("analysis") or {}), **preserved_context}
                if modification_context.get("operation_type") == "modify":
                    new_analysis["modification_context"] = modification_context
                state["analysis"] = new_analysis

            # Build enhanced query
            enhanced_query = followup_analysis.get("enhanced_query", query)

            # # Only add code context when necessary
            # if _should_include_code_context(state, followup_analysis):
            #     enhanced_query = _add_code_context(enhanced_query, state)

            # Only use followup retriever for specific scenarios
            if retriever and _needs_followup_retrieval(
                state["chat_analysis"], followup_analysis
            ):
                enhanced_query = await _add_retrieval_context(
                    enhanced_query, query, retriever, new_analysis, state
                )

            log_agent_step("Follow-up Handler", f"Enhanced query: {enhanced_query}")
            return enhanced_query

        return followup_analysis.get("enhanced_query", query)

    except Exception as e:
        log_agent_step("Follow-up Handler", f"Error processing follow-up: {str(e)}")
        return query


def _should_include_code_context(state: AgentState, followup_analysis: Dict) -> bool:
    """Determine if code context should be included"""
    # Only include code context for queries that specifically reference previous code
    preserve_context = followup_analysis.get("preserve_context", {})
    modification_context = followup_analysis.get("modification_context", {})

    return preserve_context.get(
        "refers_to_previous_code", False
    ) or modification_context.get("refers_to_previous_code", False)


def _needs_followup_retrieval(chat_analysis: Dict, followup_analysis: Dict) -> bool:
    """Determine if followup retrieval is needed"""
    # Only use followup retrieval when we need both history and additional context
    return (
        chat_analysis.get("answer_in_history", False)
        and chat_analysis.get("requires_retrieval", False)
        and not followup_analysis.get("preserve_context", {}).get("operation_type")
        in ["create", "modify"]
    )


async def _add_retrieval_context(
    enhanced_query: str,
    original_query: str,
    retriever: FollowUpRetriever,
    analysis: Dict,
    state: AgentState,
) -> str:
    """Add retrieval context only when necessary"""
    collections = _determine_collections(analysis)
    if not collections:
        return enhanced_query

    chunks = await retriever.retrieve_relevant_chunks(enhanced_query, collections)
    if not chunks:
        return enhanced_query

    # Store chunks in state
    state["collection_results"] = process_document_metadata(chunks)

    # Add only the most relevant chunks
    context_parts = [enhanced_query, "\nRelevant context:"]
    for collection, collection_chunks in chunks.items():
        for chunk in collection_chunks[
            :2
        ]:  # Limit to 2 most relevant chunks per collection
            context_parts.append(f"\nFrom {collection}:\n{chunk.page_content}")

    return "\n".join(context_parts)


def _add_code_context(query: str, state: AgentState) -> str:
    """Add relevant code context to the query"""
    parts = [query]

    # Add Apex context
    if state.get("generated_apex_code"):
        parts.append("Previously generated Apex code:\n" + state["generated_apex_code"])

    if state.get("generated_apex_test_code"):
        parts.append(
            "Previously generated Test code:\n" + state["generated_apex_test_code"]
        )

    # Add LWC context
    if state.get("lwc_code"):
        parts.append(
            "Previously generated LWC code:\n" + json.dumps(state["lwc_code"], indent=2)
        )

    if state.get("generated_lwc_test_code"):
        parts.append(
            "Previously generated LWC test code:\n"
            + json.dumps(state["generated_lwc_test_code"], indent=2)
        )

    # Add any specific code for test if present
    if state.get("apex_code_for_test"):
        parts.append("Code for test implementation:\n" + state["apex_code_for_test"])

    return "\n\n".join(parts)


async def _analyze_followup_context(context: FollowUpContext) -> Dict:
    """Analyze if query is a follow-up and enhance it with context"""
    try:
        history_text = "\n".join(
            f"{msg['role'].title()}: {msg['content']}"
            for msg in context.conversation_history
        )

        analysis_prompt = f"""
Current Analysis Context: {json.dumps(context.last_analysis) if context.last_analysis else "None"}

Conversation History:
{history_text}

New Question: {context.original_query}

Remember: Respond ONLY with the JSON object, no additional text or explanations."""

        messages = [
            SystemMessage(content=FOLLOWUP_CONTEXT_PROMPT),
            HumanMessage(content=analysis_prompt),
        ]

        response = llm_provider.query_llm.invoke(messages)
        content = response.content.strip()

        # Parse and validate response
        result = _parse_json_response(content)
        _validate_followup_result(result)

        return result

    except Exception as e:
        log_agent_step(
            "Follow-up Handler", f"Error analyzing follow-up context: {str(e)}"
        )
        return {
            "is_followup": False,
            "enhanced_query": context.original_query,
            "preserve_context": context.last_analysis or {},
        }


def _parse_json_response(content: str) -> Dict:
    """Parse JSON response with cleaning"""
    start_idx = content.find("{")
    end_idx = content.rfind("}") + 1

    if start_idx == -1 or end_idx == 0:
        raise ValueError("No valid JSON object found in response")

    json_str = content[start_idx:end_idx]

    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        # Additional cleanup if needed
        json_str = json_str.replace("\n", " ").replace("\r", "")
        json_str = re.sub(r"^[^{]*{", "{", json_str)
        json_str = re.sub(r"}[^}]*$", "}", json_str)
        return json.loads(json_str)


def _validate_followup_result(result: Dict):
    """Validate follow-up analysis result"""
    required_fields = ["is_followup", "enhanced_query", "preserve_context"]
    if not all(field in result for field in required_fields):
        raise ValueError(f"Missing required fields in response. Got: {result.keys()}")

    preserve_context = result.get("preserve_context", {})
    required_context_fields = [
        "component_name",
        "is_lwc",
        "is_apex",
        "is_test_class",
        "is_jest_test",
    ]
    if not all(field in preserve_context for field in required_context_fields):
        raise ValueError(f"Missing required preserve_context fields")


def _extract_conversation_history(state: Dict) -> List[dict]:
    """Extract relevant conversation history with technical context"""
    conversation = []
    try:
        messages = state.get("messages", [])[-4:]

        for msg in messages:
            if isinstance(msg, (HumanMessage, AIMessage)):
                role = "human" if isinstance(msg, HumanMessage) else "assistant"
                content = msg.content.strip()

                if role == "assistant":
                    content = _extract_technical_content(content)

                content = (
                    content.removeprefix("Human:").removeprefix("Assistant:").strip()
                )
                conversation.append({"role": role, "content": content})

    except Exception as e:
        log_agent_step(
            "Follow-up Handler", f"Error extracting conversation history: {str(e)}"
        )

    return conversation


def _extract_technical_content(content: str) -> str:
    """Extract relevant technical content with enhanced LWC support"""
    technical_terms = {
        # Existing terms
        "class",
        "method",
        "function",
        "component",
        "interface",
        "implementation",
        "service",
        "trigger",
        "handler",
        "controller",
        # LWC specific terms
        "lwc",
        "lightning web component",
        "@api",
        "@track",
        "@wire",
        "template",
        "jest",
        "test suite",
        "describe",
        "it block",
    }

    lines = content.split("\n")
    technical_lines = []

    for line in lines:
        lower_line = line.lower()
        # Keep lines with technical terms
        if any(term in lower_line for term in technical_terms):
            technical_lines.append(line)
        # Keep lines with class/component names (PascalCase)
        elif any(word for word in line.split() if word and word[0].isupper()):
            technical_lines.append(line)
        # Keep LWC-specific syntax
        elif any(
            indicator in line for indicator in ["@api", "@track", "@wire", "<template"]
        ):
            technical_lines.append(line)

    return " ".join(technical_lines) if technical_lines else content
