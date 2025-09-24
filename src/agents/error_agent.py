from typing import Dict
from src.utils.logging import log_agent_step
from src.core.types import AgentState
from src.core.llm import LLMProvider
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

# Initialize LLM provider
llm_provider = LLMProvider()
gen_llm = llm_provider.gen_llm


async def handle_error(state: AgentState, config=RunnableConfig) -> Dict:
    """
    Enhanced error handler with fallback to general query processor.
    Routes to general query processor for error recovery instead of ending.
    Includes loop prevention to avoid infinite error cycles.
    """
    log_agent_step("Error Handler", "Processing error state with fallback mechanism")

    try:
        # Extract error information from state
        error_state = state.get("error_state", {})
        error_location = error_state.get("location", "unknown")
        error_message = error_state.get("message", "An unknown error occurred")

        # Check for loop prevention - track error handler invocations
        error_count = state.get("error_handler_count", 0) + 1
        max_error_attempts = 3  # Maximum allowed error handler attempts

        log_agent_step(
            "Error Handler",
            f"Error #{error_count} in {error_location}: {error_message}",
        )

        # If we've exceeded maximum error attempts, end gracefully
        if error_count >= max_error_attempts:
            log_agent_step(
                "Error Handler",
                f"Maximum error attempts ({max_error_attempts}) reached, ending",
            )

            friendly_error_message = await generate_llm_error_response(
                error_location, error_message, config
            )

            return {
                "messages": friendly_error_message,
                "current_agent": "end",
                "error_handler_count": error_count,
            }

        # Check if the error came from general_query_processor to prevent immediate loop
        if error_location == "process_general_query":
            log_agent_step(
                "Error Handler",
                "Error from general query processor, ending to prevent loop",
            )

            friendly_error_message = await generate_llm_error_response(
                error_location, error_message, config
            )

            return {
                "messages": friendly_error_message,
                "current_agent": "end",
                "error_handler_count": error_count,
            }

        # For other errors, try fallback to general query processor
        log_agent_step(
            "Error Handler",
            f"Routing to general query processor as fallback (attempt {error_count})",
        )

        # Add error context to state for the general query processor
        error_context = {
            "is_error_fallback": True,
            "original_error_location": error_location,
            "original_error_message": error_message,
            "error_handler_count": error_count,
            "fallback_message": "I encountered an issue with your request. Let me try a different approach to help you.",
        }

        return {
            "current_agent": "general_query_processor",
            "error_context": error_context,
            "error_handler_count": error_count,
            # Preserve original query for fallback processing
            "enhanced_query": state.get("query", ""),
        }

    except Exception as e:
        # Critical error in error handler itself - fallback to simple message
        log_agent_step("Error Handler", f"Critical error in error handler: {str(e)}")
        return {
            "messages": "I encountered an error while processing your request. Please try again with a different query.",
            "current_agent": "end",
            "error_handler_count": state.get("error_handler_count", 0) + 1,
        }


async def generate_llm_error_response(
    error_location: str, error_message: str, config=RunnableConfig
) -> str:
    """
    Use LLM to generate a friendly, informative error message based on the technical error details.
    """
    prompt = f"""You are a helpful AI assistant for Salesforce development. An error occurred while processing a user's request.
    
Technical Error Details:
- Location: {error_location}
- Error Message: {error_message}

Please create a friendly, concise error message (3-5 sentences maximum) that:
1. Acknowledges the error in simple terms
2. Briefly explains what might have gone wrong in user-friendly language
3. Suggests 1-2 specific actions the user could take to resolve the issue
4. Maintains a helpful, supportive tone throughout

Do not include technical details like stack traces or code locations. Focus only on what would be useful for the user to know.
"""

    try:
        # Create message for LLM request
        messages = [HumanMessage(content=prompt)]

        # Get response from LLM, passing the config parameter
        response = await llm_provider.gen_llm.ainvoke(messages, config=config)

        # Return the generated content
        return response.content
    except Exception as e:
        # If LLM call fails, fall back to simple formatted message
        log_agent_step(
            "Error Handler", f"Failed to generate LLM error message: {str(e)}"
        )
        return "I encountered an issue while processing your request. Please try rephrasing your query or providing more specific details."
