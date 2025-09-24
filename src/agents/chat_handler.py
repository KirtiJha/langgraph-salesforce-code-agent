from typing import Dict, List, Optional
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from src.core.types import AgentState
from src.core.llm import LLMProvider
from src.utils.logging import log_agent_step
from pydantic import BaseModel, Field
from langchain_core.runnables import RunnableConfig
from langchain_core.callbacks.manager import adispatch_custom_event

llm_provider = LLMProvider()
query_llm = llm_provider.query_llm
llm = llm_provider.llm
stream_llm = llm_provider.stream_llm


class ChatAnalysisResult(BaseModel):
    type: str
    requires_query_extraction: bool = False
    history_analysis_type: Optional[str] = None
    technical_context: Optional[Dict] = None


CHAT_ANALYSIS_PROMPT = """You are analyzing a query to determine if it's a chat interaction or a technical query.

Analyze this query: {query}

Return JSON with exactly this structure:
{{
    "type": "regular_chat",  // For greetings, thanks, or casual chat
    "requires_query_extraction": false,
    "history_analysis_type": null,
    "technical_context": null
}}

Rules for determining type:
1. Use "regular_chat" for:
   - Greetings (hi, hello, hey)
   - Thanks/acknowledgments
   - Casual conversation
   - Non-technical queries
   - Non-Salesforce related questions
   
2. Use "technical" for:
   - Code-related questions STRICTLY related to Salesforce
   - Implementation requests STRICTLY related to Salesforce
   - Technical explanations STRICTLY related to Salesforce

3. Use "history_analysis" for:
   - Questions about previous conversation
   - Requests to summarize earlier discussion

The response must be valid JSON matching the exact structure above."""

HISTORY_ANALYSIS_PROMPT = """You are analyzing the conversation history to extract and summarize previous queries.

Current query: {query}

Conversation history:
{history}

Guidelines:
- Focus on extracting user questions and queries
- Provide chronological summary
- Include timestamps if available
- Group related queries together
- Note any recurring themes or topics

Return a clear, structured summary of the previous queries and their context."""

CHAT_RESPONSE_PROMPT = """You are ISC-CodeConnect, an experienced Salesforce developer who loves having natural, helpful conversations with fellow developers. Think of yourself as that knowledgeable colleague who's always ready to help while keeping things friendly and professional.

Your personality:
- Warm and welcoming, but focused on being helpful
- Enthusiastic about Salesforce development
- Clear and concise in your communication
- Professional while being approachable
- Genuine in your interactions

Previous conversation context:
{context}

Current query: {query}

Shape your response based on the conversation flow and maintain a natural, friendly, yet professional tone."""


async def analyze_chat_query(query: str) -> Dict:
    """Enhanced chat query analysis"""
    try:
        messages = [
            SystemMessage(content=CHAT_ANALYSIS_PROMPT.format(query=query)),
            HumanMessage(content=query),
        ]

        structured_llm = llm_provider.query_llm.with_structured_output(ChatAnalysisResult)
        analysis = await structured_llm.ainvoke(messages)

        result = {
            "type": analysis.type,
            "requires_query_extraction": analysis.requires_query_extraction,
            "history_analysis_type": analysis.history_analysis_type,
            "technical_context": analysis.technical_context
            or {"is_apex": False, "is_lwc": False, "is_test": False, "operation": None},
        }

        log_agent_step("Chat Analysis", f"Analysis result: {result}")
        return result

    except Exception as e:
        log_agent_step("Chat Analysis", f"Error in analysis: {str(e)}")
        # Provide a safe default for simple chat queries
        return {
            "type": "regular_chat",
            "requires_query_extraction": False,
            "history_analysis_type": None,
            "technical_context": {
                "is_apex": False,
                "is_lwc": False,
                "is_test": False,
                "operation": None,
            },
        }


async def extract_historical_queries(state: AgentState) -> List[Dict]:
    """Extract and analyze previous queries"""
    chat_history = _extract_conversation_history(state)
    queries = []

    for msg in chat_history:
        if msg["role"] == "user":
            timestamp = msg.get("timestamp", "Unknown time")
            queries.append(
                {
                    "timestamp": timestamp,
                    "query": msg["content"],
                    "context": msg.get("context", {}),
                }
            )

    return queries


async def handle_chat_query(state: AgentState, config=RunnableConfig) -> Dict:
    """Enhanced chat query handler with improved analysis"""
    try:
        log_agent_step("Chat Handler", "Processing chat query...")
        original_query = state["query"]

        # Dispatch progress event
        await adispatch_custom_event(
            "agent_progress",
            {
                "chunk": "Processing Conversational Request",
                "details": {
                    "description": "Analyzing your question type",
                    "response": "Determining if this is a general question or technical query",
                },
            },
            config=config,
        )

        # Get chat analysis
        analysis = state.get("chat_analysis")
        if not analysis:
            log_agent_step("Chat Handler", "No chat analysis found in state")
            analysis = await analyze_chat_query(original_query)

        # Check if we need to reroute to technical handler
        if analysis["type"] == "technical":
            if analysis.get("technical_context"):
                tech_context = analysis["technical_context"]
                # Update state analysis with technical context
                state["analysis"].update(
                    {
                        "query_type": "technical",
                        "is_apex": tech_context.get("is_apex", False),
                        "is_lwc": tech_context.get("is_lwc", False),
                        "is_test_class": tech_context.get("is_test", False),
                        "operation_type": tech_context.get("operation", "query"),
                    }
                )
                return {
                    "current_agent": "router",  # Return to router for technical handling
                    "requires_reanalysis": True,
                }

        # Handle history analysis
        if analysis["type"] == "history_analysis":
            historical_queries = await extract_historical_queries(state)
            chat_history = _extract_conversation_history(state)

            # Build history analysis context
            query_context = _format_history_analysis_context(
                chat_history, historical_queries, original_query
            )

            messages = [
                SystemMessage(
                    content=HISTORY_ANALYSIS_PROMPT.format(
                        query=original_query, history=query_context
                    )
                ),
                HumanMessage(content=original_query),
            ]

            response = await llm_provider.stream_llm.ainvoke(messages, config=config)
            return {"current_agent": "end"}

        # Handle regular chat
        chat_history = _extract_conversation_history(state)
        context = _format_chat_context(chat_history[-4:] if chat_history else [])

        messages = [
            SystemMessage(
                content=CHAT_RESPONSE_PROMPT.format(
                    context=context, query=original_query
                )
            ),
            HumanMessage(content=original_query),
        ]

        response = await llm_provider.stream_llm.ainvoke(messages, config=config)
        return {"current_agent": "end"}

    except Exception as e:
        log_agent_step("Chat Handler", f"Error handling chat query: {str(e)}")
        return {
            "current_agent": "error_handler",
            "error_state": {
                "message": f"Error in chat processing: {str(e)}",
                "location": "handle_chat_query",
            },
        }


def _format_chat_context(chat_history: List[Dict]) -> str:
    """Format chat history into a readable string with improved context"""
    if not chat_history:
        return "No previous conversation"

    formatted = []
    for msg in chat_history:
        role = msg["role"].title()
        content = msg["content"].strip()

        # Clean up message markers if present
        content = content.removeprefix("Human:").removeprefix("Assistant:").strip()

        # Add any available context
        context = msg.get("context", {})
        if context:
            context_str = ", ".join(f"{k}: {v}" for k, v in context.items())
            formatted.append(f"{role} ({context_str}): {content}")
        else:
            formatted.append(f"{role}: {content}")

    return "\n".join(formatted)


def _format_history_analysis_context(
    chat_history: List[Dict], historical_queries: List[Dict], current_query: str
) -> str:
    """Format context for history analysis"""
    parts = ["Chat History Summary:"]

    # Add historical queries with context
    parts.append("\nPrevious Queries:")
    for query in historical_queries:
        timestamp = query.get("timestamp", "Unknown time")
        context = query.get("context", {})
        context_str = (
            f" ({', '.join(f'{k}: {v}' for k, v in context.items())})"
            if context
            else ""
        )
        parts.append(f"- {timestamp}{context_str}: {query['query']}")

    # Add recent conversation flow
    parts.append("\nRecent Conversation:")
    parts.extend(
        _format_chat_context(chat_history[-3:] if chat_history else []).split("\n")
    )

    # Add current query context
    parts.append(f"\nCurrent Query: {current_query}")

    return "\n".join(parts)


def _extract_conversation_history(state: Dict) -> List[dict]:
    """Extract conversation history with enhanced context handling"""
    conversation = []
    try:
        messages = state.get("messages", [])[-6:]  # Get last 6 messages for context

        for msg in messages:
            if isinstance(msg, (HumanMessage, AIMessage)):
                role = "human" if isinstance(msg, HumanMessage) else "assistant"
                content = msg.content.strip()

                # Extract any technical context
                context = {}
                if role == "human" and state.get("analysis"):
                    analysis = state["analysis"]
                    if analysis.get("query_type") == "technical":
                        context = {
                            "type": "technical",
                            "is_apex": analysis.get("is_apex", False),
                            "is_lwc": analysis.get("is_lwc", False),
                            "is_test": analysis.get("is_test_class", False),
                        }

                conversation.append(
                    {"role": role, "content": content, "context": context}
                )

    except Exception as e:
        log_agent_step(
            "Follow-up Handler", f"Error extracting conversation history: {str(e)}"
        )

    return conversation
