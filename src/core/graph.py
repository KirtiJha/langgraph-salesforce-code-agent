from typing import Dict
import asyncio
from src.core.types import AgentState
from langgraph.graph import END, Graph, StateGraph
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.checkpoint.memory import MemorySaver

# from src.agents.route_agent import route_query
from src.agents.enhanced_route_query import route_query, handle_incomplete_query
from src.agents.supervisor_agent import decompose_query, process_stage_completion
from src.agents.retrieval_agents import (
    retrieve_apex_chunks,
    retrieve_lwc_chunks,
    retrieve_jest_test_chunks,
    retrieve_relevant_context,
    retrieve_lwc_context,
    retrieve_apex_code_by_name,
    retrieve_test_code_by_name,
    retrieve_lwc_code_by_name,
    retrieve_lwc_modification_context,
    retrieve_apex_test_context,
    retrieve_modification_context,
    retrieve_apex_test_modification_context,
)
from src.agents.analysis_agents import (
    analyze_context_needs,
    analyze_lwc_context_needs,
    analyze_jest_test_context_needs,
    explain_code,
    analyze_apex_test_needs,
    analyze_lwc_modification_needs,
    analyze_modification_needs,
)
from src.agents.generator_agents import (
    generate_apex_code,
    generate_lwc_code,
    process_lwc_modification,
    modify_lwc_apex,
    modify_lwc_js,
    modify_lwc_html,
    generate_lwc_html,
    generate_lwc_apex,
    generate_lwc_js,
    modify_apex_code,
)
from src.agents.test_agents import (
    generate_jest_tests,
    generate_jest_tests_direct,
    explain_jest_tests,
    generate_apex_test_code,
    plan_apex_test_implementation,
    generate_test_setup,
    generate_stubs,
    generate_test_methods,
    jest_test_modifier,
    modify_apex_test_code,
    generate_method_test,
    finalize_apex_test_code,
)

from src.agents.evaluation_agent import evaluate_response, evaluate_stage_progress
from src.agents.chat_handler import handle_chat_query
from src.agents.error_agent import handle_error
from src.agents.query_processor import process_general_query
from src.utils.logging import log_agent_step


async def create_graph() -> Graph:
    """Create workflow graph with all flows preserved and new Apex paths"""
    workflow = StateGraph(AgentState)

    # Add all nodes
    # Core routing and error handling
    workflow.add_node("chat_handler", handle_chat_query)
    workflow.add_node("incomplete_query_handler", handle_incomplete_query)
    workflow.add_node("router", route_query)
    workflow.add_node("error_handler", handle_error)
    workflow.add_node("general_query_processor", process_general_query)

    # Supervisor agent nodes
    workflow.add_node("supervisor", decompose_query)
    workflow.add_node("stage_processor", process_stage_completion)
    workflow.add_node("stage_evaluator", evaluate_stage_progress)

    workflow.add_node("html_modifier", modify_lwc_html)
    workflow.add_node("js_modifier", modify_lwc_js)
    workflow.add_node("apex_modifier", modify_lwc_apex)

    # Retrieval nodes
    workflow.add_node("apex_retriever", retrieve_apex_chunks)
    workflow.add_node("lwc_retriever", retrieve_lwc_chunks)
    workflow.add_node("explainer", explain_code)
    workflow.add_node("apex_code_retriever", retrieve_apex_code_by_name)
    workflow.add_node("test_code_retriever", retrieve_test_code_by_name)
    workflow.add_node("lwc_code_retriever", retrieve_lwc_code_by_name)

    workflow.add_node("lwc_mod_analyzer", analyze_lwc_modification_needs)
    workflow.add_node("lwc_mod_retriever", retrieve_lwc_modification_context)

    # Context analysis nodes
    workflow.add_node("context_analyzer", analyze_context_needs)
    workflow.add_node("context_retriever", retrieve_relevant_context)
    workflow.add_node("modification_context_analyzer", analyze_modification_needs)
    workflow.add_node("modification_retriever", retrieve_modification_context)
    workflow.add_node("lwc_context_analyzer", analyze_lwc_context_needs)
    workflow.add_node("lwc_context_retriever", retrieve_lwc_context)

    workflow.add_node("lwc_html_generator", generate_lwc_html)
    workflow.add_node("lwc_js_generator", generate_lwc_js)
    workflow.add_node("lwc_apex_generator", generate_lwc_apex)

    # Code generation nodes
    workflow.add_node("apex_generator", generate_apex_code)
    workflow.add_node("apex_code_modifier", modify_apex_code)
    workflow.add_node("analyze_test_needs", analyze_apex_test_needs)
    workflow.add_node("retrieve_apex_test_context", retrieve_apex_test_context)
    workflow.add_node(
        "retrieve_apex_test_modification_context",
        retrieve_apex_test_modification_context,
    )
    workflow.add_node("generate_method_test", generate_method_test)
    workflow.add_node("apex_test_modifier", modify_apex_test_code)
    workflow.add_node("apex_test_planner", plan_apex_test_implementation)
    workflow.add_node("test_setup_generator", generate_test_setup)
    workflow.add_node("test_stub_generator", generate_stubs)
    workflow.add_node("finalize_apex_test_code", finalize_apex_test_code)
    workflow.add_node("test_method_generator", generate_test_methods)
    workflow.add_node("apex_test_generator", generate_apex_test_code)
    # workflow.add_node("apex_combined_generator", generate_apex_combined)
    workflow.add_node("lwc_generator", generate_lwc_code)
    workflow.add_node("lwc_modifier", process_lwc_modification)

    # Test related nodes
    workflow.add_node("jest_test_context_analyzer", analyze_jest_test_context_needs)
    workflow.add_node("jest_test_generator", generate_jest_tests)
    workflow.add_node("jest_test_retriever", retrieve_jest_test_chunks)
    workflow.add_node("jest_test_explainer", explain_jest_tests)
    workflow.add_node("jest_test_generator_direct", generate_jest_tests_direct)
    workflow.add_node("jest_test_modifier", jest_test_modifier)

    workflow.add_node("evaluator", evaluate_response)

    # Router edges for all paths
    workflow.add_conditional_edges(
        "router",
        lambda x: x["current_agent"],
        {
            "incomplete_query_handler": "incomplete_query_handler",
            "chat_handler": "chat_handler",
            # General query path
            "general_query_processor": "general_query_processor",
            # Query flows
            "apex_retriever": "apex_retriever",
            "test_code_retriever": "test_code_retriever",
            "lwc_retriever": "lwc_retriever",
            "explainer": "explainer",
            "jest_test_retriever": "jest_test_retriever",
            # Creation flows - Apex
            "context_analyzer": "context_analyzer",
            "apex_generator": "apex_generator",
            "analyze_test_needs": "analyze_test_needs",
            "apex_test_generator": "apex_test_generator",
            # "apex_combined_generator": "apex_combined_generator",
            "apex_code_retriever": "apex_code_retriever",
            # Creation flows - LWC
            "lwc_code_retriever": "lwc_code_retriever",
            "lwc_context_analyzer": "lwc_context_analyzer",
            "jest_test_context_analyzer": "jest_test_context_analyzer",
            "jest_test_generator_direct": "jest_test_generator_direct",
            "jest_test_generator": "jest_test_generator",
            "lwc_modifier": "lwc_modifier",
            "lwc_generator": "lwc_generator",
            # Error and end states
            "error_handler": "error_handler",
            "end": END,
        },
    )

    # Add edges for supervisor nodes
    workflow.add_conditional_edges(
        "supervisor",
        lambda x: x["current_agent"],
        {
            "router": "router",
            "error_handler": "error_handler",
        },
    )

    workflow.add_conditional_edges(
        "stage_processor",
        lambda x: x["current_agent"],
        {
            "router": "router",
            "end": END,
            "error_handler": "error_handler",
            "stage_evaluator": "stage_evaluator",
        },
    )

    # Note: stage_evaluator uses Command routing, so no conditional edges needed

    # Define original path maps for nodes that will be processed by the supervisor override
    default_original_path_map = {"end": END, "error_handler": "error_handler"}

    jest_test_generator_original_path_map = {
        "jest_test_generator": "jest_test_generator",  # It can loop back to itself
        "end": END,
        "error_handler": "error_handler",
    }

    # Maps node names to their original non-supervisor conditional routing logic's path_map
    # These are the nodes whose conditional logic will be redefined here.
    nodes_and_original_maps = {
        "apex_generator": default_original_path_map,
        "lwc_generator": default_original_path_map,
        "explainer": default_original_path_map,
        "apex_test_generator": default_original_path_map,
        "lwc_modifier": default_original_path_map,
        "jest_test_generator": jest_test_generator_original_path_map,
        "generate_method_test": default_original_path_map,
        "apex_test_modifier": default_original_path_map,
        "finalize_apex_test_code": default_original_path_map,
        "jest_test_explainer": default_original_path_map,
        "jest_test_generator_direct": default_original_path_map,
        "apex_code_modifier": default_original_path_map,
        "html_modifier": default_original_path_map,
        "js_modifier": default_original_path_map,
        "apex_modifier": default_original_path_map,
        "general_query_processor": default_original_path_map,
    }

    # Update/Define conditional edges for specific nodes to incorporate supervisor logic.
    # This will be the ONLY conditional edge definition for these nodes,
    # replacing any subsequent definitions for them.
    for node_name, original_map in nodes_and_original_maps.items():
        if node_name in workflow.nodes:
            combined_path_map = {
                "_SUPERVISOR_ROUTE_": "stage_processor",
                **original_map,  # Unpack keys like "end", "error_handler", etc.
            }

            # Path function to decide routing based on supervisor status or current_agent
            # state.get("current_agent") is used as the key for original_map
            path_func = lambda state, nm_closure=node_name: (
                "_SUPERVISOR_ROUTE_"
                if state.get("supervisor_active", False)
                else state.get("current_agent")
            )

            workflow.add_conditional_edges(node_name, path_func, combined_path_map)

    workflow.add_conditional_edges(
        "incomplete_query_handler",
        lambda x: x["current_agent"],
        {"end": END},
    )

    workflow.add_conditional_edges(
        "chat_handler",
        lambda x: x["current_agent"],
        {
            "router": "router",  # Route back to router for technical queries
            "end": END,  # End for regular chat
            "error_handler": "error_handler",  # Handle any errors
        },
    )
    # General query and error paths
    # workflow.add_conditional_edges(
    #     "general_query_processor",
    #     lambda x: x["current_agent"],
    #     {"end": END, "error_handler": "error_handler"},
    # )

    # Query explanation flows
    # workflow.add_edge("apex_retriever", "explainer")
    # workflow.add_edge("lwc_retriever", "explainer")
    # workflow.add_conditional_edges(
    #     "explainer", lambda x: x["current_agent"] == "end", {True: END, False: "router"}
    # )

    # Apex flows
    # Context analysis and retrieval
    workflow.add_conditional_edges(
        "apex_retriever",
        lambda x: x["current_agent"],
        {
            "explainer": "explainer",
            "end": END,
            "error_handler": "error_handler",
        },
    )

    workflow.add_conditional_edges(
        "lwc_retriever",
        lambda x: x["current_agent"],
        {
            "explainer": "explainer",
            "end": END,
            "error_handler": "error_handler",
        },
    )

    workflow.add_conditional_edges(
        "context_analyzer",
        lambda x: x["current_agent"],
        {
            "context_retriever": "context_retriever",
            "end": END,
            "error_handler": "error_handler",
        },
    )
    workflow.add_conditional_edges(
        "context_retriever",
        lambda x: x["current_agent"],
        {
            "apex_generator": "apex_generator",
            "end": END,
            "error_handler": "error_handler",
        },
    )

    workflow.add_conditional_edges(
        "analyze_test_needs",
        lambda x: x["current_agent"],
        {
            "retrieve_apex_test_context": "retrieve_apex_test_context",
            "retrieve_apex_test_modification_context": "retrieve_apex_test_modification_context",
            "error_handler": "error_handler",
        },
    )

    workflow.add_conditional_edges(
        "retrieve_apex_test_context",
        lambda x: x["current_agent"],
        {
            "apex_test_generator": "apex_test_generator",
            "apex_test_planner": "apex_test_planner",
            "error_handler": "error_handler",
        },
    )

    workflow.add_conditional_edges(
        "retrieve_apex_test_modification_context",
        lambda x: x["current_agent"],
        {
            "apex_test_modifier": "apex_test_modifier",
            "error_handler": "error_handler",
        },
    )

    # Code retriever flow
    workflow.add_conditional_edges(
        "apex_code_retriever",
        lambda x: x["current_agent"],
        {
            "analyze_test_needs": "analyze_test_needs",
            "modification_context_analyzer": "modification_context_analyzer",
            "error_handler": "error_handler",
        },
    )

    workflow.add_conditional_edges(
        "test_code_retriever",
        lambda x: x["current_agent"],
        {"analyze_test_needs": "analyze_test_needs", "error_handler": "error_handler"},
    )

    # LWC flows
    workflow.add_conditional_edges(
        "jest_test_context_analyzer",
        lambda x: x["current_agent"],
        {
            "jest_test_generator": "jest_test_generator",
            "jest_test_modifier": "jest_test_modifier",
            "end": END,
            "error_handler": "error_handler",
        },
    )
    workflow.add_conditional_edges(
        "jest_test_retriever",
        lambda x: x["current_agent"],
        {
            "jest_test_explainer": "jest_test_explainer",
            "jest_test_context_analyzer": "jest_test_context_analyzer",
            "end": END,
            "error_handler": "error_handler",
        },
    )

    workflow.add_conditional_edges(
        "lwc_code_retriever",
        lambda x: x["current_agent"],
        {
            "lwc_mod_analyzer": "lwc_mod_analyzer",  # For modification
            "jest_test_context_analyzer": "jest_test_context_analyzer",  # For test
            "jest_test_retriever": "jest_test_retriever",
            "error_handler": "error_handler",
        },
    )

    # Add edges for modification flow
    workflow.add_conditional_edges(
        "lwc_mod_analyzer",
        lambda x: x["current_agent"],
        {
            "lwc_context_retriever": "lwc_context_retriever",
            "error_handler": "error_handler",
        },
    )

    workflow.add_conditional_edges(
        "lwc_mod_retriever",
        lambda x: x["current_agent"],
        {"html_modifier": "html_modifier", "error_handler": "error_handler"},
    )

    workflow.add_conditional_edges(
        "lwc_context_analyzer",
        lambda x: x["current_agent"],
        {
            "lwc_context_retriever": "lwc_context_retriever",
            "end": END,
            "error_handler": "error_handler",
        },
    )

    workflow.add_conditional_edges(
        "lwc_context_retriever",
        lambda x: x["current_agent"],
        {
            "lwc_html_generator": "lwc_html_generator",
            "html_modifier": "html_modifier",
            "end": END,
            "error_handler": "error_handler",
        },
    )

    # Jest test specific flows
    workflow.add_conditional_edges(
        "jest_test_modifier",
        lambda x: x["current_agent"],
        {"end": END, "error_handler": "error_handler"},
    )

    workflow.add_conditional_edges(
        "error_handler",
        lambda x: x["current_agent"],
        {
            "end": END,
            "general_query_processor": "general_query_processor",
        },
    )

    # Set entry point - supervisor is now the first node
    workflow.set_entry_point("supervisor")

    memory = MemorySaver()

    return workflow.compile(checkpointer=memory)
