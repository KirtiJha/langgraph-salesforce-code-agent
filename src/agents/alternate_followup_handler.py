from typing import Dict, List, Optional
from dataclasses import dataclass
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_community.document_compressors import FlashrankRerank
from langchain.retrievers import ContextualCompressionRetriever
from src.core.types import AgentState
from src.utils.logging import log_agent_step
from src.core.llm import LLMProvider
from src.config.settings import settings

llm_provider = LLMProvider()
query_llm = llm_provider.query_llm


@dataclass
class FollowUpContext:
    """Enhanced context container for follow-up processing"""

    query: str
    conversation_history: List[dict]
    current_analysis: Optional[Dict] = None
    previous_analysis: Optional[Dict] = None


class FollowUpRetriever:
    """Enhanced retriever for follow-up context"""

    def __init__(self, vectorstores: Dict):
        self.vectorstores = vectorstores
        self.compressor = FlashrankRerank(
            top_n=3, score_threshold=0.65, model="ms-marco-TinyBERT-L-2-v2"
        )

    async def retrieve_relevant_chunks(
        self, query: str, collection_names: List[str], k: int = 3
    ) -> Dict:
        """Retrieve and rerank relevant chunks with enhanced collection handling"""
        results = {}

        # Ensure collection_names is a list
        if isinstance(collection_names, str):
            collection_names = [collection_names]

        for collection in collection_names:
            if collection not in self.vectorstores:
                continue

            try:
                base_retriever = self.vectorstores[collection].as_retriever(
                    search_type="mmr",
                    search_kwargs={
                        "k": k,
                        "fetch_k": settings.FETCH_K,
                        "param": {"ef": settings.EF},
                        "lambda_mult": 0.7,
                    },
                )

                compression_retriever = ContextualCompressionRetriever(
                    base_compressor=self.compressor, base_retriever=base_retriever
                )

                chunks = await compression_retriever.aget_relevant_documents(query)
                if chunks:
                    results[collection] = chunks

            except Exception as e:
                log_agent_step(
                    "Follow-up Retriever",
                    f"Error retrieving from {collection}: {str(e)}",
                )

        return results

    async def invoke(self, query: str, collection_names: List[str], k: int = 3) -> Dict:
        """Invoke method for compatibility with the retrieval interface"""
        return await self.retrieve_relevant_chunks(query, collection_names, k)


class FollowUpHandler:
    """Enhanced follow-up handler with improved context handling"""

    def __init__(self, retriever=None):
        self.retriever = retriever

    async def process_followup(self, state: AgentState) -> str:
        """Process potential follow-up questions with enhanced context handling"""
        log_agent_step("Follow-up Handler", f"Processing query: '{state['query']}'")

        try:
            # Extract history and create context
            history = self._extract_conversation_history(state)
            context = FollowUpContext(
                query=state["query"],
                conversation_history=history,
                current_analysis=state.get("analysis", {}),
                previous_analysis=state.get("previous_analysis", {}),
            )

            # Check if it's a follow-up
            is_followup = self._is_followup(context)
            log_agent_step("Follow-up Detection", f"Is followup: {is_followup}")
            
            if not is_followup:
                log_agent_step("Follow-up Handler", "Not a followup - returning original query")
                return state["query"]

            # Update state
            state["is_followup"] = True
            if state["analysis"]["query_type"] == "technical":
                state["analysis"]["query_type"] = "followup"
                log_agent_step("Follow-up Handler", "Updated query type to 'followup'")

            # Enhance query
            log_agent_step("Follow-up Handler", "Enhancing query with conversation context")
            enhanced_query = await self._enhance_query(context)
            log_agent_step("Enhanced Query", f"Original: '{state['query']}' -> Enhanced: '{enhanced_query}'")

            # Add retrieval context if needed
            if self._needs_retrieval_context(state, context):
                log_agent_step("Follow-up Handler", "Adding retrieval context")
                collection_names = state["analysis"].get("collection_name", [])
                enhanced_query = await self._add_retrieval_context(
                    enhanced_query, collection_names, state
                )

            return enhanced_query

        except Exception as e:
            log_agent_step("Follow-up Handler", f"Error processing followup: {str(e)}")
            return state["query"]

    def _is_followup(self, context: FollowUpContext) -> bool:
        """Enhanced follow-up detection - if there's conversation history, it's a followup"""
        
        # Primary rule: If there's any conversation history, treat as followup
        if context.conversation_history:
            log_agent_step("Follow-up Detection", f"Found {len(context.conversation_history)} previous messages - treating as followup")
            return True
        
        # No conversation history means it's an initial query
        log_agent_step("Follow-up Detection", "No conversation history - treating as initial query")
        return False

    async def _enhance_query(self, context: FollowUpContext) -> str:
        """Enhance query with relevant context and code type awareness"""
        history_text = self._format_history(context.conversation_history)

        system_prompt = """You are a query enhancement specialist for a Salesforce code assistant. Your task is to convert follow-up questions into complete, standalone queries that preserve context and technical details.

Guidelines:
1. Identify the type of code being discussed (Apex, LWC, Tests) from the conversation history
2. Preserve technical context and requirements from conversation history
3. Maintain code-specific terminology and class names mentioned in previous messages
4. Keep existing modification intentions clear
5. For implementation requests, include the context of what was discussed previously
6. DO NOT generate code - only generate enhanced query text

Examples of query enhancement (NOT code generation):

Implementation Requests:
- "can you create an apex class showing the implementation" -> "Create an Apex class implementation for [topic discussed in previous messages]"
- "show me the code" -> "Provide the [Apex/LWC] code implementation for [context from conversation]"
- "can you implement this" -> "Implement the [specific feature/functionality] in [Apex/LWC] that was discussed"

Apex Enhancements:
- "Add error handling" -> "Add error handling to the AccountProcessor apex class implementation"
- "Make it better" -> "Optimize the SOQL queries in the previously generated AccountProcessor class"
- "can you add more methods" -> "Add additional methods to the [ClassName] Apex class for [functionality discussed]"

LWC Enhancements:
- "Add sorting" -> "Add column sorting functionality to the previously implemented data table LWC"
- "Handle errors" -> "Implement error handling in the accountList LWC's data loading methods"
- "can you show the component" -> "Create the Lightning Web Component implementation for [functionality discussed]"

Test Enhancements:
- "Add more coverage" -> "Add test methods to cover negative scenarios in the AccountProcessorTest class"
- "Test edge cases" -> "Add edge case test methods to the previously generated Jest test suite"
- "Give me the complete test class" -> "Provide the complete test class implementation for [ClassName] with all necessary test methods"

Context Extraction Rules:
- Look for class names, feature names, or functionality mentioned in conversation history
- If specific names aren't found, use descriptive terms like "the feature discussed" or "the functionality mentioned"
- Preserve the intent and scope of the original conversation
- Include relevant technical details from previous messages

CRITICAL: Return ONLY the enhanced query text as a single sentence or question. Do NOT generate any code, explanations, or additional content."""

        user_content = f"""Chat History:
{history_text}

Latest Question: {context.query}

Convert this into a standalone, enhanced query that preserves all technical context:"""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_content),
        ]

        try:
            response = llm_provider.query_llm.invoke(messages)
            enhanced_query = response.content.strip()
            log_agent_step("Enhanced Follow-up Query", enhanced_query)
            return enhanced_query
        except Exception as e:
            log_agent_step("Query Enhancement", f"Error: {str(e)}")
            return context.query

    def _needs_retrieval_context(
        self, state: AgentState, context: FollowUpContext
    ) -> bool:
        """Determine if retrieval context is needed with improved logic"""
        analysis = state.get("analysis", {})
        query_lower = context.query.lower()

        # Always include retrieval context for followups since they build on previous conversation
        if context.conversation_history:
            log_agent_step("Retrieval Context", "Including retrieval context for followup query")
            return True

        # Check for implementation or example needs
        needs_implementation = any(
            word in query_lower
            for word in ["how", "implement", "example", "show", "code", "create", "build", "generate"]
        )

        # Check modification context
        if analysis.get("modification_context"):
            mod_context = analysis["modification_context"]
            if mod_context.get("refers_to_previous_code"):
                return True

        # Skip retrieval for create operations only if we already have code context
        if analysis.get("operation_type") == "create" and any(key in state for key in ["generated_apex_code", "lwc_code"]):
            return False

        return analysis.get("requires_retrieval", True) or needs_implementation

    async def _add_retrieval_context(
        self, enhanced_query: str, collection_names: List[str], state: AgentState
    ) -> str:
        """Add retrieval context with improved collection handling"""
        if not self.retriever or not collection_names:
            return enhanced_query

        try:
            chunks = await self.retriever.invoke(enhanced_query, collection_names, k=3)

            if not chunks:
                return enhanced_query

            # Store results in state
            state["collection_results"] = chunks

            # Add context to query
            context_parts = [enhanced_query, "\nRelevant context:"]
            for collection, docs in chunks.items():
                for doc in docs[:1]:
                    context_parts.append(f"\nFrom {collection}:\n{doc.page_content}")

            return "\n".join(context_parts)

        except Exception as e:
            log_agent_step("Retrieval Context", f"Error: {str(e)}")
            return enhanced_query

    def _extract_conversation_history(self, state: Dict) -> List[dict]:
        """Extract conversation history with enhanced technical context"""
        conversation = []
        try:
            messages = state.get("messages", [])
            
            # Get more history for better context (last 8 messages instead of 6)
            recent_messages = messages[-8:] if len(messages) > 8 else messages

            for i, msg in enumerate(recent_messages):
                if isinstance(msg, (HumanMessage, AIMessage)):
                    role = "human" if isinstance(msg, HumanMessage) else "assistant"
                    content = msg.content.strip()

                    # Extract technical context from any available analysis
                    context = {}
                    if role == "human":
                        # Try to get analysis from either previous_analysis or current analysis
                        analysis = state.get("previous_analysis") or state.get("analysis", {})
                        if analysis and analysis.get("query_type") in ["technical", "followup"]:
                            context = {
                                "type": "technical",
                                "is_apex": analysis.get("is_apex", False),
                                "is_lwc": analysis.get("is_lwc", False),
                                "is_test": analysis.get("is_test_class", False),
                                "operation": analysis.get("operation_type"),
                            }

                    conversation.append(
                        {
                            "role": role, 
                            "content": content, 
                            "context": context,
                            "message_index": i
                        }
                    )

            log_agent_step("Conversation History", f"Extracted {len(conversation)} messages from history")

        except Exception as e:
            log_agent_step(
                "Follow-up Handler", f"Error extracting conversation history: {str(e)}"
            )

        return conversation

    def _format_history(self, history: List[dict]) -> str:
        """Format conversation history with enhanced context preservation"""
        formatted = []
        for msg in history:
            role = msg["role"].title()
            content = msg["content"].strip()
            context = msg.get("context", {})
            msg_index = msg.get("message_index", "?")

            # Add technical context if available
            if context:
                context_str = []
                if context.get("type") == "technical":
                    if context.get("is_apex"):
                        context_str.append("Apex")
                    if context.get("is_lwc"):
                        context_str.append("LWC")
                    if context.get("is_test"):
                        context_str.append("Test")
                    if context.get("operation"):
                        context_str.append(f"Operation: {context['operation']}")

                if context_str:
                    formatted.append(
                        f"[{msg_index}] {role} ({', '.join(context_str)}): {content}"
                    )
                else:
                    formatted.append(f"[{msg_index}] {role}: {content}")
            else:
                formatted.append(f"[{msg_index}] {role}: {content}")

        return "\n".join(formatted)
