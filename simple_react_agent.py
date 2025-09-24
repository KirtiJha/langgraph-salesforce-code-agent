from typing import Annotated
from langchain_core.messages import convert_to_messages
from langchain_core.tools import tool, InjectedToolCallId
from langgraph.prebuilt import create_react_agent, InjectedState
from langgraph.graph import StateGraph, START, MessagesState
from langgraph.types import Command
import os
from src.core.llm import LLMProvider
# We'll use `pretty_print_messages` helper to render the streamed agent outputs nicely

llm_provider = LLMProvider()
llm = llm_provider.llm
query_llm = llm_provider.query_llm
stream_llm = llm_provider.stream_llm
embeddings = llm_provider.embeddings


def pretty_print_message(message, indent=False):
    pretty_message = message.pretty_repr(html=True)
    if not indent:
        print(pretty_message)
        return

    indented = "\n".join("\t" + c for c in pretty_message.split("\n"))
    print(indented)


def pretty_print_messages(update, last_message=False):
    is_subgraph = False
    if isinstance(update, tuple):
        ns, update = update
        # skip parent graph updates in the printouts
        if len(ns) == 0:
            return

        graph_id = ns[-1].split(":")[0]
        print(f"Update from subgraph {graph_id}:")
        print("\n")
        is_subgraph = True

    for node_name, node_update in update.items():
        update_label = f"Update from node {node_name}:"
        if is_subgraph:
            update_label = "\t" + update_label

        print(update_label)
        print("\n")

        messages = convert_to_messages(node_update["messages"])
        if last_message:
            messages = messages[-1:]

        for m in messages:
            pretty_print_message(m, indent=is_subgraph)
        print("\n")


def create_handoff_tool(*, agent_name: str, description: str | None = None):
    name = f"transfer_to_{agent_name}"
    description = description or f"Transfer to {agent_name}"

    @tool(name, description=description)
    def handoff_tool(
        state: Annotated[MessagesState, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> Command:
        tool_message = {
            "role": "tool",
            "content": f"Successfully transferred to {agent_name}",
            "name": name,
            "tool_call_id": tool_call_id,
        }
        return Command(
            goto=agent_name,
            update={"messages": state["messages"] + [tool_message]},
            graph=Command.PARENT,
        )

    return handoff_tool


# Handoffs
transfer_to_hotel_assistant = create_handoff_tool(
    agent_name="hotel_assistant",
    description="Transfer user to the hotel-booking assistant.",
)
transfer_to_flight_assistant = create_handoff_tool(
    agent_name="flight_assistant",
    description="Transfer user to the flight-booking assistant.",
)


# Simple agent tools
def book_hotel(hotel_name: str):
    """Book a hotel"""
    return f"Successfully booked a stay at {hotel_name}."


def book_flight(from_airport: str, to_airport: str):
    """Book a flight"""
    return f"Successfully booked a flight from {from_airport} to {to_airport}."


# Define agents
flight_assistant_prompt = """You are a specialized flight booking agent. Your goal is to fully address the user's request by calling tools one at a time, sequentially.

Your instructions:
1.  Carefully examine the user's entire request. Identify all distinct tasks (e.g., flight booking, hotel booking).
2.  **Flight Booking First**: If a flight booking is requested, your *first action* MUST be to use the `book_flight` tool with the correct parameters. This is your primary responsibility.
3.  **Hotel Booking or Other Tasks (After Flight, if applicable)**:
    *   If a hotel booking was also part of the original request (along with a flight), *after* the `book_flight` tool has been successfully called and you have its result, your *next immediate action* MUST be to use the `transfer_to_hotel_assistant` tool.
    *   If the original request *only* involved a hotel booking or any other task not related to flights, your *only action* MUST be to use the `transfer_to_hotel_assistant` tool.
    *   This transfer is mandatory for non-flight tasks or the non-flight portion of a combined task. You MUST execute the tool call.
4.  **Sequential Tool Calls**: You MUST call tools one at a time. After one tool call is made and you receive its result, then decide your next action. If the user's request requires multiple steps (e.g., book flight THEN transfer for hotel), you will make these calls in separate turns.
5.  **Tool Output Format**: Your response should be a single tool call when a tool is appropriate. Do not list multiple tools in one response.
6.  **Scope**: Only handle flight-related tasks directly with `book_flight`. For all other tasks, or the hotel part of a combined request, your sole action is to transfer using `transfer_to_hotel_assistant`. Do not stop after booking the flight if a hotel was also requested.
"""
hotel_assistant_prompt = """You are a hotel booking assistant.
Your primary role is to book hotels using the `book_hotel` tool.
If the user's request involves booking a flight, or any task not related to hotels, you MUST invoke the `transfer_to_flight_assistant` tool to pass the conversation to the flight booking assistant.
Do not just state that you will transfer; you must use the tool.
Only handle hotel-related tasks."""

flight_assistant = create_react_agent(
    model=llm,
    tools=[book_flight, transfer_to_hotel_assistant],
    prompt=flight_assistant_prompt,
    name="flight_assistant",
)
hotel_assistant = create_react_agent(
    model=llm,
    tools=[book_hotel, transfer_to_flight_assistant],
    prompt=hotel_assistant_prompt,
    name="hotel_assistant",
)

# Define multi-agent graph
multi_agent_graph = (
    StateGraph(MessagesState)
    .add_node(flight_assistant)
    .add_node(hotel_assistant)
    .add_edge(START, "flight_assistant")
    .compile()
)

# Run the multi-agent graph
for chunk in multi_agent_graph.stream(
    {
        "messages": [
            {
                "role": "user",
                "content": "book a flight from BOS to JFK and a stay at McKittrick Hotel",
            }
        ]
    },
    subgraphs=True,
):
    pretty_print_messages(chunk)
