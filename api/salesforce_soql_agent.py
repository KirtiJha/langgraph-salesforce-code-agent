# api/salesforce_soql_agent.py
import os
import json
import re
import logging
from typing import Dict, List, Optional, Annotated, Any, TypedDict, Literal, Union
from datetime import datetime
import asyncio

from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage, BaseMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.callbacks.manager import adispatch_custom_event
from langgraph.graph import StateGraph, END, START
from langgraph.graph.message import AnyMessage, add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command
from pydantic import BaseModel, Field

from api.salesforce_tools import SalesforceTools
from src.core.llm import LLMProvider

# Pydantic models for structured output
class QueryAnalysisResult(BaseModel):
    """Query analysis result with complexity and requirements"""
    complexity: Literal["simple", "moderate", "complex"] = Field(
        description="Complexity level of the query"
    )
    requires_relationships: bool = Field(
        description="Whether the query requires relationships between objects"
    )
    estimated_object_count: int = Field(
        description="Estimated number of objects involved"
    )
    analysis_summary: str = Field(
        description="Brief summary of the query analysis"
    )

class ObjectIdentificationResult(BaseModel):
    """Object identification result"""
    relevant_objects: List[str] = Field(
        description="List of relevant Salesforce objects"
    )
    primary_object: str = Field(
        description="Primary object for the query"
    )
    relationship_paths: List[str] = Field(
        default_factory=list,
        description="Relationship paths between objects"
    )

class FieldAnalysisResult(BaseModel):
    """Field analysis result with proper SOQL structure"""
    select_fields: List[str] = Field(
        description="List of fields to select in proper SOQL format"
    )
    where_conditions: List[str] = Field(
        default_factory=list,
        description="List of WHERE conditions in proper SOQL format"
    )
    relationships_used: List[str] = Field(
        default_factory=list,
        description="List of relationships used in the query"
    )
    field_mapping: Dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of requested fields to actual Salesforce field names"
    )

class SOQLBuildResult(BaseModel):
    """SOQL build result with complete query"""
    select_clause: List[str] = Field(
        description="SELECT clause fields"
    )
    from_clause: str = Field(
        description="FROM clause with primary object"
    )
    where_clause: str = Field(
        default="",
        description="WHERE clause conditions"
    )
    limit_clause: str = Field(
        default="",
        description="LIMIT clause if applicable"
    )
    order_by_clause: str = Field(
        default="",
        description="ORDER BY clause if applicable"
    )
    full_query: str = Field(
        description="Complete SOQL query"
    )
    relationships_used: List[str] = Field(
        default_factory=list,
        description="Relationships used in the query"
    )

# Import salesforce_connections from main module
def get_salesforce_connections():
    """Get salesforce_connections from main module"""
    try:
        import sys
        logger.info(f"Available modules: {[m for m in sys.modules.keys() if 'main' in m]}")
        
        # Try multiple ways to get the connections
        if 'api.main' in sys.modules:
            main_module = sys.modules['api.main']
            if hasattr(main_module, 'salesforce_connections'):
                connections = main_module.salesforce_connections
                logger.info(f"Found salesforce_connections from sys.modules: {list(connections.keys())}")
                return connections
        
        # Alternative: try importing directly
        from api.main import salesforce_connections
        logger.info(f"Found salesforce_connections from direct import: {list(salesforce_connections.keys())}")
        return salesforce_connections
    except ImportError as e:
        logger.warning(f"Could not import salesforce_connections: {e}")
        return {}
    except Exception as e:
        logger.error(f"Error accessing salesforce_connections: {e}")
        return {}

logger = logging.getLogger(__name__)

class SalesforceAgentState(TypedDict):
    """State for the Salesforce SOQL Agent with comprehensive tracking"""
    
    # Core state
    messages: Annotated[List[AnyMessage], add_messages]
    query: str
    natural_language_query: str
    sf_connection_id: Optional[str]
    
    # Chat history from request payload
    conversation_history: Optional[List[Dict[str, str]]]
    
    # Query analysis
    query_analysis: Optional[Dict[str, Any]]
    decomposed_steps: Optional[List[Dict[str, Any]]]
    current_step_index: Optional[int]
    step_results: Optional[Dict[int, Dict[str, Any]]]
    
    # Salesforce metadata tracking
    identified_objects: Optional[List[str]]
    object_metadata: Optional[Dict[str, Any]]
    required_fields: Optional[Dict[str, List[str]]]
    relationships: Optional[Dict[str, Any]]
    relationship_chain: Optional[List[Dict[str, Any]]]
    
    # SOQL building components
    soql_components: Optional[Dict[str, Any]]
    partial_soql: Optional[str]
    final_soql: Optional[str]
    soql_validation_result: Optional[Dict[str, Any]]
    
    # Tool execution tracking
    tools_used: List[str]
    tool_results: Dict[str, Any]
    
    # Context and routing
    current_agent: str
    next_agent: Optional[str]
    context: Optional[Dict[str, Any]]
    
    # Streaming and progress
    progress_messages: List[Dict[str, Any]]
    
    # Error handling
    error_state: Optional[Dict[str, Any]]
    retry_count: int
    
    # Final output
    final_response: Optional[Dict[str, Any]]
    processing_metrics: Optional[Dict[str, Any]]

class SOQLQueryAnalysis(BaseModel):
    """Structured analysis of natural language SOQL queries"""
    
    query_type: Literal[
        "simple_select",
        "complex_select", 
        "aggregation",
        "relationship_query",
        "parent_to_child",
        "child_to_parent",
        "multi_object",
        "count_query",
        "date_range",
        "conditional_complex"
    ]
    complexity: Literal["simple", "moderate", "complex"]
    requires_relationships: bool
    primary_intent: str
    identified_entities: Dict[str, List[str]]  # objects, fields, conditions
    potential_objects: List[str]
    required_field_types: List[str]
    filters_needed: List[str]
    aggregation_needed: bool
    sorting_needed: bool
    limit_needed: bool

class SOQLStepAnalysis(BaseModel):
    """Analysis for individual SOQL building steps"""
    
    step_id: int
    description: str
    action_type: Literal[
        "identify_objects",
        "get_object_metadata", 
        "identify_fields",
        "map_relationships",
        "build_select_clause",
        "build_from_clause",
        "build_where_clause",
        "build_joins",
        "validate_soql",
        "optimize_query"
    ]
    target_objects: List[str]
    parameters: Dict[str, Any]
    dependencies: List[int]  # step IDs this depends on
    expected_output_type: str

class SalesforceSOQLAgent:
    """Advanced Salesforce SOQL Agent using LangGraph with ReAct pattern for text-to-SOQL generation"""
    
    def __init__(self, sf_connection_id: str, sf_tools: Optional['SalesforceTools'] = None):
        self.sf_connection_id = sf_connection_id
        self.sf_tools = sf_tools  # Accept SalesforceTools instance directly
        self.llm_provider = LLMProvider()
        
        # Initialize the graph
        self.graph = None
        self.memory = MemorySaver()
        self._initialize_graph()
    
    async def _ensure_sf_tools_initialized(self):
        """Ensure SalesforceTools is initialized from existing connection"""
        if not self.sf_tools:
            # Try to get from direct connection passing first
            salesforce_connections = get_salesforce_connections()
            logger.info(f"Looking for connection {self.sf_connection_id} in {list(salesforce_connections.keys())}")
            
            if self.sf_connection_id in salesforce_connections:
                self.sf_tools = salesforce_connections[self.sf_connection_id]["sf_tools"]
                logger.info(f"Successfully initialized SalesforceTools from existing connection: {self.sf_connection_id}")
            else:
                logger.error(f"Salesforce connection not found: {self.sf_connection_id}. Available connections: {list(salesforce_connections.keys())}")
                raise ValueError(f"Salesforce connection not found: {self.sf_connection_id}")
        else:
            logger.info(f"Using directly provided SalesforceTools instance for connection: {self.sf_connection_id}")
        return self.sf_tools
    
    def _initialize_graph(self):
        """Initialize the LangGraph workflow for SOQL generation"""
        try:
            # Create the workflow
            workflow = StateGraph(SalesforceAgentState)
            
            # Add nodes
            workflow.add_node("query_analyzer", self._query_analyzer_node)
            workflow.add_node("step_decomposer", self._step_decomposer_node)
            workflow.add_node("object_identifier", self._object_identifier_node)
            workflow.add_node("metadata_fetcher", self._metadata_fetcher_node)
            workflow.add_node("field_analyzer", self._field_analyzer_node)
            workflow.add_node("relationship_mapper", self._relationship_mapper_node)
            workflow.add_node("soql_builder", self._soql_builder_node)
            workflow.add_node("soql_validator", self._soql_validator_node)
            workflow.add_node("soql_optimizer", self._soql_optimizer_node)
            workflow.add_node("response_generator", self._response_generator_node)
            workflow.add_node("error_handler", self._error_handler_node)
            workflow.add_node("chat_handler", self._chat_handler_node)
            
            # Add conditional edges for routing
            workflow.add_conditional_edges(
                START,
                self._route_initial_query,
                {
                    "query_analyzer": "query_analyzer",
                    "chat_handler": "chat_handler",
                    "error_handler": "error_handler"
                }
            )
            
            workflow.add_conditional_edges(
                "query_analyzer",
                self._route_after_analysis,
                {
                    "step_decomposer": "step_decomposer",
                    "object_identifier": "object_identifier",
                    "error_handler": "error_handler"
                }
            )
            
            workflow.add_conditional_edges(
                "step_decomposer",
                self._route_after_decomposition,
                {
                    "object_identifier": "object_identifier",
                    "error_handler": "error_handler"
                }
            )
            
            workflow.add_conditional_edges(
                "object_identifier",
                self._route_after_object_identification,
                {
                    "metadata_fetcher": "metadata_fetcher",
                    "error_handler": "error_handler"
                }
            )
            
            workflow.add_conditional_edges(
                "metadata_fetcher",
                self._route_after_metadata_fetch,
                {
                    "field_analyzer": "field_analyzer",
                    "object_identifier": "object_identifier",  # Re-analyze if objects missing
                    "error_handler": "error_handler"
                }
            )
            
            workflow.add_conditional_edges(
                "field_analyzer",
                self._route_after_field_analysis,
                {
                    "relationship_mapper": "relationship_mapper",
                    "soql_builder": "soql_builder",  # Skip relationships for simple queries
                    "metadata_fetcher": "metadata_fetcher",  # Get more metadata if needed
                    "error_handler": "error_handler"
                }
            )
            
            workflow.add_conditional_edges(
                "relationship_mapper",
                self._route_after_relationship_mapping,
                {
                    "soql_builder": "soql_builder",
                    "metadata_fetcher": "metadata_fetcher",  # Get relationship metadata
                    "error_handler": "error_handler"
                }
            )
            
            workflow.add_conditional_edges(
                "soql_builder",
                self._route_after_soql_building,
                {
                    "soql_validator": "soql_validator",
                    "field_analyzer": "field_analyzer",  # Re-analyze if fields missing
                    "relationship_mapper": "relationship_mapper",  # Re-map if relationships wrong
                    "error_handler": "error_handler"
                }
            )
            
            workflow.add_conditional_edges(
                "soql_validator",
                self._route_after_validation,
                {
                    "soql_optimizer": "soql_optimizer",
                    "soql_builder": "soql_builder",  # Rebuild if validation fails
                    "response_generator": "response_generator",  # Skip optimization for simple queries
                    "error_handler": "error_handler"
                }
            )
            
            # Final edges
            workflow.add_edge("soql_optimizer", "response_generator")
            workflow.add_edge("response_generator", END)
            workflow.add_edge("chat_handler", END)
            workflow.add_edge("error_handler", END)
            
            # Compile the graph with memory
            self.graph = workflow.compile(checkpointer=self.memory)
            
            logger.info(f"Salesforce SOQL Agent initialized for connection: {self.sf_connection_id}")
            
        except Exception as e:
            logger.error(f"Error initializing Salesforce SOQL Agent: {str(e)}")
            raise
    
    def _correct_soql_syntax(self, soql_query: str) -> str:
        """Correct common SOQL syntax issues that differ from SQL"""
        try:
            corrected_query = soql_query
            
            # Fix date function issues
            # Replace YEAR(field) = YEAR(TODAY()) patterns
            year_pattern = r'YEAR\s*\(\s*([^)]+)\s*\)\s*=\s*YEAR\s*\(\s*TODAY\s*\(\s*\)\s*\)'
            corrected_query = re.sub(year_pattern, r'CALENDAR_YEAR(\1) = 2024', corrected_query, flags=re.IGNORECASE)
            
            # Replace YEAR(field) = specific_year patterns
            year_specific_pattern = r'YEAR\s*\(\s*([^)]+)\s*\)\s*=\s*(\d{4})'
            corrected_query = re.sub(year_specific_pattern, r'CALENDAR_YEAR(\1) = \2', corrected_query, flags=re.IGNORECASE)
            
            # Replace TODAY() function with TODAY literal
            corrected_query = re.sub(r'TODAY\s*\(\s*\)', 'TODAY', corrected_query, flags=re.IGNORECASE)
            
            # Replace common date function equivalents
            date_replacements = {
                r'YEAR\s*\(\s*([^)]+)\s*\)\s*=\s*YEAR\s*\(\s*GETDATE\s*\(\s*\)\s*\)': r'CALENDAR_YEAR(\1) = 2024',
                r'DATEPART\s*\(\s*year\s*,\s*([^)]+)\s*\)': r'CALENDAR_YEAR(\1)',
                r'NOW\s*\(\s*\)': 'NOW',
                r'CURRENT_DATE\s*\(\s*\)': 'TODAY',
            }
            
            for pattern, replacement in date_replacements.items():
                corrected_query = re.sub(pattern, replacement, corrected_query, flags=re.IGNORECASE)
            
            # Fix cross-object query issues
            # Detect invalid cross-object WHERE clauses like "Account.Id = Contact.AccountId"
            cross_object_pattern = r'WHERE\s+([^.]+)\.([^=\s]+)\s*=\s*([^.]+)\.([^=\s\n]+)'
            cross_object_match = re.search(cross_object_pattern, corrected_query, re.IGNORECASE)
            
            if cross_object_match:
                obj1, field1, obj2, field2 = cross_object_match.groups()
                
                # If it's Account and Contact, convert to proper relationship query
                if (obj1.lower() == 'account' and obj2.lower() == 'contact') or \
                   (obj1.lower() == 'contact' and obj2.lower() == 'account'):
                    
                    # Extract fields from SELECT clause
                    select_match = re.search(r'SELECT\s+(.*?)\s+FROM', corrected_query, re.IGNORECASE | re.DOTALL)
                    if select_match:
                        fields = select_match.group(1).strip()
                        
                        # Split into Account and Contact fields
                        account_fields = []
                        contact_fields = []
                        
                        for field in fields.split(','):
                            field = field.strip()
                            if field.lower().startswith('account.'):
                                account_fields.append(field.replace('Account.', '').replace('account.', ''))
                            elif field.lower().startswith('contact.'):
                                contact_fields.append(field.replace('Contact.', '').replace('contact.', ''))
                        
                        # Build proper relationship query
                        if account_fields and contact_fields:
                            account_select = ', '.join(account_fields)
                            contact_select = ', '.join(contact_fields)
                            
                            # Parse WHERE clause to get additional conditions
                            where_match = re.search(r'WHERE\s+(.*?)(?:ORDER|GROUP|LIMIT|$)', corrected_query, re.IGNORECASE | re.DOTALL)
                            additional_where = ""
                            if where_match:
                                where_clause = where_match.group(1).strip()
                                # Remove the cross-object condition
                                where_clause = re.sub(cross_object_pattern, '', where_clause, flags=re.IGNORECASE).strip()
                                if where_clause and not where_clause.startswith('AND'):
                                    additional_where = f" WHERE {where_clause}"
                                elif where_clause.startswith('AND'):
                                    additional_where = f" WHERE {where_clause[3:].strip()}"
                            
                            # Build the corrected query as parent-to-child relationship
                            corrected_query = f"SELECT {account_select}, (SELECT {contact_select} FROM Contacts) FROM Account{additional_where}"
            
            logger.info(f"Original SOQL: {soql_query}")
            logger.info(f"Corrected SOQL: {corrected_query}")
            
            return corrected_query
            
        except Exception as e:
            logger.warning(f"Error correcting SOQL syntax: {str(e)}, returning original query")
            return soql_query
    
    async def _query_analyzer_node(self, state: SalesforceAgentState, config: RunnableConfig) -> Dict[str, Any]:
        """Analyze the natural language query to understand intent and complexity"""
        try:
            query = state["natural_language_query"]
            
            await adispatch_custom_event(
                "progress_update",
                {"step": "query_analysis", "message": "Analyzing your query..."},
                config=config
            )
            
            # Use structured LLM to analyze the query
            analysis_prompt = f"""
            Analyze this natural language query for Salesforce SOQL generation:
            Query: "{query}"
            
            Determine:
            1. Query complexity level (simple/moderate/complex)
            2. Whether relationships between objects are needed
            3. Estimate how many Salesforce objects are involved
            4. Provide a brief analysis summary
            
            Consider the query complex if it involves:
            - Multiple object relationships
            - Complex date/time filtering
            - Aggregations or grouping
            - Nested queries or subqueries
            
            Consider it moderate if it involves:
            - Single object with multiple fields
            - Basic filtering or sorting
            - Simple date comparisons
            
            Consider it simple if it involves:
            - Single object queries
            - Basic field selection
            - Minimal filtering
            """
            
            messages = [
                SystemMessage(content="You are an expert at analyzing Salesforce SOQL queries."),
                HumanMessage(content=analysis_prompt)
            ]
            
            # Get structured analysis
            structured_llm = self.llm_provider.llm.with_structured_output(QueryAnalysisResult)
            analysis = await structured_llm.ainvoke(messages)
            analysis_data = analysis.dict()
            
            # Store analysis results
            updated_state = {
                "query_analysis": analysis_data,
                "current_agent": "query_analyzer",
                "progress_messages": state["progress_messages"] + [
                    {
                        "step": "query_analysis",
                        "message": f"Query analyzed as {analysis_data.get('complexity', 'moderate')} complexity",
                        "timestamp": datetime.now().isoformat()
                    }
                ]
            }
            
            return updated_state
            
        except Exception as e:
            logger.error(f"Error in query analyzer: {str(e)}")
            return {
                "error_state": {
                    "node": "query_analyzer",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                },
                "current_agent": "error_handler"
            }
    
    async def _step_decomposer_node(self, state: SalesforceAgentState, config: RunnableConfig) -> Dict[str, Any]:
        """Decompose complex queries into sequential steps"""
        try:
            query_analysis = state["query_analysis"]
            complexity = query_analysis.get("complexity", "moderate")
            
            if complexity == "simple":
                # Skip decomposition for simple queries
                return {
                    "decomposed_steps": [],
                    "current_step_index": 0,
                    "current_agent": "step_decomposer"
                }
            
            await adispatch_custom_event(
                "progress_update",
                {"step": "step_decomposition", "message": "Breaking down complex query..."},
                config=config
            )
            
            # Use LLM to decompose the query into steps
            decomposition_prompt = f"""
            Based on this query analysis, decompose the SOQL generation into sequential steps:
            Query: "{state['natural_language_query']}"
            Analysis: {json.dumps(query_analysis, indent=2)}
            
            Create a step-by-step plan to build the SOQL query. Each step should:
            1. Have a clear action type
            2. Specify target objects/fields
            3. Include dependencies on previous steps
            
            Return as JSON array of steps.
            """
            
            llm = self.llm_provider.llm
            response = await llm.ainvoke([HumanMessage(content=decomposition_prompt)])
            
            # Parse decomposition
            decomposition_text = response.content
            json_match = re.search(r'```(?:json)?\s*(\[.*?\])\s*```', decomposition_text, re.DOTALL)
            if json_match:
                steps = json.loads(json_match.group(1))
            else:
                try:
                    steps = json.loads(decomposition_text)
                except:
                    # Fallback: create basic steps
                    steps = [
                        {"step_id": 1, "action_type": "identify_objects", "description": "Identify Salesforce objects"},
                        {"step_id": 2, "action_type": "get_object_metadata", "description": "Get object metadata"},
                        {"step_id": 3, "action_type": "identify_fields", "description": "Identify required fields"},
                        {"step_id": 4, "action_type": "build_select_clause", "description": "Build SOQL query"}
                    ]
            
            return {
                "decomposed_steps": steps,
                "current_step_index": 0,
                "step_results": {},
                "current_agent": "step_decomposer",
                "progress_messages": state["progress_messages"] + [
                    {
                        "step": "step_decomposition",
                        "message": f"Query decomposed into {len(steps)} steps",
                        "timestamp": datetime.now().isoformat()
                    }
                ]
            }
            
        except Exception as e:
            logger.error(f"Error in step decomposer: {str(e)}")
            return {
                "error_state": {
                    "node": "step_decomposer",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                },
                "current_agent": "error_handler"
            }
    
    async def _object_identifier_node(self, state: SalesforceAgentState, config: RunnableConfig) -> Dict[str, Any]:
        """Identify relevant Salesforce objects from the query"""
        try:
            # Ensure SalesforceTools is initialized
            await self._ensure_sf_tools_initialized()
            
            await adispatch_custom_event(
                "progress_update",
                {"step": "object_identification", "message": "Identifying Salesforce objects..."},
                config=config
            )
            
            query = state["natural_language_query"]
            query_analysis = state.get("query_analysis", {})
            
            # Get all available objects
            all_objects = await self.sf_tools.get_all_objects()
            object_names = [obj['name'] for obj in all_objects[:50]]  # Limit for context
            
            # Use structured LLM to identify objects
            identification_prompt = f"""
            Given this natural language query: "{query}"
            
            From this list of available Salesforce objects, identify which ones are most relevant:
            {', '.join(object_names)}
            
            Consider:
            1. Direct mentions of object names
            2. Synonyms or related terms (e.g., "customers" -> "Account", "deals" -> "Opportunity")
            3. Common business terms mapping to standard objects
            4. If multiple objects are needed, identify the primary object and relationship paths
            
            Common mappings:
            - customers, companies, organizations -> Account
            - contacts, people -> Contact
            - deals, sales, opportunities -> Opportunity
            - tickets, issues -> Case
            - prospects -> Lead
            - employees, staff -> User
            
            Primary object should be the main focus of the query.
            Relationship paths should use dot notation (e.g., ["Account.Contacts", "Contact.Account"]).
            """
            
            messages = [
                SystemMessage(content="You are an expert at mapping business terms to Salesforce objects."),
                HumanMessage(content=identification_prompt)
            ]
            
            # Get structured identification
            structured_llm = self.llm_provider.llm.with_structured_output(ObjectIdentificationResult)
            identification = await structured_llm.ainvoke(messages)
            identified_data = identification.dict()
            
            identified_objects = identified_data.get("relevant_objects", [])
            
            return {
                "identified_objects": identified_objects,
                "primary_object": identified_data.get("primary_object", identified_objects[0] if identified_objects else "Account"),
                "relationship_paths": identified_data.get("relationship_paths", []),
                "current_agent": "object_identifier",
                "tools_used": state["tools_used"] + ["get_all_objects"],
                "tool_results": {
                    **state["tool_results"],
                    "object_identification": identified_data
                },
                "progress_messages": state["progress_messages"] + [
                    {
                        "step": "object_identification",
                        "message": f"Identified {len(identified_objects)} relevant objects",
                        "timestamp": datetime.now().isoformat()
                    }
                ]
            }
            
        except Exception as e:
            logger.error(f"Error in object identifier: {str(e)}")
            return {
                "error_state": {
                    "node": "object_identifier",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                },
                "current_agent": "error_handler"
            }
    
    async def _metadata_fetcher_node(self, state: SalesforceAgentState, config: RunnableConfig) -> Dict[str, Any]:
        """Fetch detailed metadata for identified objects"""
        try:
            # Ensure SalesforceTools is initialized
            await self._ensure_sf_tools_initialized()
            
            identified_objects = state.get("identified_objects", [])
            
            if not identified_objects:
                return {
                    "error_state": {
                        "node": "metadata_fetcher",
                        "error": "No objects identified to fetch metadata",
                        "timestamp": datetime.now().isoformat()
                    },
                    "current_agent": "error_handler"
                }
            
            await adispatch_custom_event(
                "progress_update",
                {"step": "metadata_fetching", "message": f"Fetching metadata for {len(identified_objects)} objects..."},
                config=config
            )
            
            object_metadata = {}
            
            for obj_info in identified_objects:
                try:
                    # Handle both string and dict formats
                    if isinstance(obj_info, dict):
                        obj_name = obj_info.get("object_name")
                        confidence = obj_info.get("confidence_score", 1.0)
                    else:
                        obj_name = obj_info
                        confidence = 1.0
                    
                    if not obj_name:
                        continue
                        
                    # Get object describe
                    obj_describe = await self.sf_tools.get_object_describe(obj_name)
                    
                    # Get fields
                    fields = await self.sf_tools.get_object_fields(obj_name)
                    
                    # Get relationships
                    relationships = await self.sf_tools.get_relationships(obj_name)
                    
                    object_metadata[obj_name] = {
                        "describe": obj_describe,
                        "fields": fields,
                        "relationships": relationships
                    }
                    
                except Exception as e:
                    logger.warning(f"Error fetching metadata for {obj_name if 'obj_name' in locals() else obj_info}: {str(e)}")
                    if 'obj_name' in locals() and obj_name:
                        object_metadata[obj_name] = {
                            "error": str(e)
                        }
            
            return {
                "object_metadata": object_metadata,
                "current_agent": "metadata_fetcher",
                "tools_used": state["tools_used"] + ["get_object_describe", "get_object_fields", "get_relationships"],
                "tool_results": {
                    **state["tool_results"],
                    "metadata_fetch": object_metadata
                },
                "progress_messages": state["progress_messages"] + [
                    {
                        "step": "metadata_fetching", 
                        "message": f"Fetched metadata for {len(object_metadata)} objects",
                        "timestamp": datetime.now().isoformat()
                    }
                ]
            }
            
        except Exception as e:
            logger.error(f"Error in metadata fetcher: {str(e)}")
            return {
                "error_state": {
                    "node": "metadata_fetcher",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                },
                "current_agent": "error_handler"
            }
    
    async def _field_analyzer_node(self, state: SalesforceAgentState, config: RunnableConfig) -> Dict[str, Any]:
        """Analyze and identify required fields from the query"""
        try:
            query = state["natural_language_query"]
            object_metadata = state.get("object_metadata", {})
            
            await adispatch_custom_event(
                "progress_update",
                {"step": "field_analysis", "message": "Analyzing required fields..."},
                config=config
            )
            
            # Create field analysis prompt
            fields_info = {}
            for obj_name, metadata in object_metadata.items():
                if "fields" in metadata:
                    fields_info[obj_name] = [
                        {
                            "name": field["name"],
                            "label": field.get("label", ""),
                            "type": field.get("type", ""),
                            "relationshipName": field.get("relationshipName")
                        }
                        for field in metadata["fields"][:20]  # Limit for context
                    ]
            
            field_analysis_prompt = f"""
            Given this natural language query: "{query}"
            And these available fields for each object:
            {json.dumps(fields_info, indent=2)}
            
            Analyze and identify:
            1. Fields to SELECT (in proper SOQL format)
            2. WHERE conditions (using proper SOQL syntax)
            3. Any relationships used
            4. Field mappings from requested terms to actual field names
            
            Important SOQL syntax rules:
            - Use TODAY for current date (not TODAY())
            - Use CALENDAR_YEAR() for year functions, not YEAR()
            - For date filtering, use date literals like 2024-01-01
            - Cross-object queries need proper relationship syntax
            - Field names must match exactly (case sensitive)
            
            For relationships:
            - Child to Parent: Contact.Account.Name
            - Parent to Child: Account.Contacts (requires subquery)
            """
            
            messages = [
                SystemMessage(content="You are an expert at analyzing Salesforce fields and SOQL syntax."),
                HumanMessage(content=field_analysis_prompt)
            ]
            
            # Get structured field analysis
            structured_llm = self.llm_provider.llm.with_structured_output(FieldAnalysisResult)
            analysis = await structured_llm.ainvoke(messages)
            field_data = analysis.dict()
            
            # Convert field analysis to the expected format for compatibility
            required_fields = {}
            for obj_name in object_metadata.keys():
                # Extract fields for each object from select_fields
                obj_fields = []
                for field in field_data.get("select_fields", []):
                    if field.startswith(f"{obj_name}."):
                        obj_fields.append(field.split(".", 1)[1])
                    elif "." not in field and obj_name in object_metadata:
                        # Assume it belongs to primary object if no prefix
                        obj_fields.append(field)
                
                if obj_fields:
                    required_fields[obj_name] = obj_fields
            
            return {
                "required_fields": required_fields,
                "field_analysis_result": field_data,
                "current_agent": "field_analyzer",
                "progress_messages": state["progress_messages"] + [
                    {
                        "step": "field_analysis",
                        "message": f"Analyzed fields for {len(required_fields)} objects",
                        "timestamp": datetime.now().isoformat()
                    }
                ]
            }
            
        except Exception as e:
            logger.error(f"Error in field analyzer: {str(e)}")
            return {
                "error_state": {
                    "node": "field_analyzer",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                },
                "current_agent": "error_handler"
            }
    
    async def _relationship_mapper_node(self, state: SalesforceAgentState, config: RunnableConfig) -> Dict[str, Any]:
        """Map relationships between objects for complex queries"""
        try:
            query_analysis = state.get("query_analysis", {})
            requires_relationships = query_analysis.get("requires_relationships", False)
            
            if not requires_relationships:
                return {
                    "relationships": {},
                    "relationship_chain": [],
                    "current_agent": "relationship_mapper"
                }
            
            await adispatch_custom_event(
                "progress_update",
                {"step": "relationship_mapping", "message": "Mapping object relationships..."},
                config=config
            )
            
            object_metadata = state.get("object_metadata", {})
            identified_objects = state.get("identified_objects", [])
            
            # Analyze relationships between identified objects
            relationships = {}
            relationship_chain = []
            
            for obj_name, metadata in object_metadata.items():
                if "relationships" in metadata:
                    obj_relationships = metadata["relationships"]
                    relationships[obj_name] = obj_relationships
                    
                    # Build relationship chains
                    for rel in obj_relationships:
                        if rel.get("referenceTo") in identified_objects:
                            relationship_chain.append({
                                "from_object": obj_name,
                                "to_object": rel["referenceTo"],
                                "relationship_name": rel["relationshipName"],
                                "field_name": rel["name"],
                                "type": "lookup"
                            })
            
            # Use LLM to determine which relationships are needed for the query
            query = state["natural_language_query"]
            relationship_prompt = f"""
            Given this query: "{query}"
            And these available relationships: {json.dumps(relationship_chain, indent=2)}
            
            Determine which relationships are needed and in what order to satisfy the query.
            Consider parent-to-child and child-to-parent relationships.
            
            Return JSON with the relationship chain needed for the SOQL query.
            """
            
            llm = self.llm_provider.llm
            response = await llm.ainvoke([HumanMessage(content=relationship_prompt)])
            
            # Parse relationship analysis
            response_text = response.content
            json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response_text, re.DOTALL)
            if json_match:
                relationship_analysis = json.loads(json_match.group(1))
            else:
                relationship_analysis = {"needed_relationships": relationship_chain[:3]}  # Fallback
            
            return {
                "relationships": relationships,
                "relationship_chain": relationship_analysis.get("needed_relationships", []),
                "current_agent": "relationship_mapper",
                "progress_messages": state["progress_messages"] + [
                    {
                        "step": "relationship_mapping",
                        "message": f"Mapped {len(relationship_chain)} relationships",
                        "timestamp": datetime.now().isoformat()
                    }
                ]
            }
            
        except Exception as e:
            logger.error(f"Error in relationship mapper: {str(e)}")
            return {
                "error_state": {
                    "node": "relationship_mapper",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                },
                "current_agent": "error_handler"
            }
    
    async def _soql_builder_node(self, state: SalesforceAgentState, config: RunnableConfig) -> Dict[str, Any]:
        """Build the SOQL query from analyzed components"""
        try:
            await adispatch_custom_event(
                "progress_update",
                {"step": "soql_building", "message": "Building SOQL query..."},
                config=config
            )
            
            query = state["natural_language_query"]
            query_analysis = state.get("query_analysis", {})
            required_fields = state.get("required_fields", {})
            relationships = state.get("relationship_chain", [])
            identified_objects = state.get("identified_objects", [])
            primary_object = state.get("primary_object", identified_objects[0] if identified_objects else "Account")
            field_analysis = state.get("field_analysis_result", {})
            
            # Build SOQL using structured output
            soql_prompt = f"""
            Build a SOQL query for this request: "{query}"
            
            Available components:
            - Primary Object: {primary_object}
            - Objects: {identified_objects}
            - Required fields: {json.dumps(required_fields, indent=2)}
            - Field analysis: {json.dumps(field_analysis, indent=2)}
            - Relationships: {json.dumps(relationships, indent=2)}
            
            CRITICAL SOQL SYNTAX RULES:
            1. Date filtering - use SOQL date literals:
               ✓ "CreatedDate = THIS_YEAR" (current year)
               ✓ "CreatedDate = LAST_N_DAYS:30" (last 30 days)
               ✓ "CreatedDate >= 2024-01-01" (specific date)
               ✗ "YEAR(CreatedDate) = YEAR(TODAY())" (SQL syntax - NOT valid SOQL)
               ✗ "TODAY()" (function - use "TODAY" literal)
            
            2. Cross-object queries:
               ✓ "SELECT Account.Name, (SELECT FirstName FROM Contacts) FROM Account" (subquery)
               ✓ "SELECT Contact.FirstName, Contact.Account.Name FROM Contact" (parent relationship)
               ✗ "FROM Account WHERE Account.Id = Contact.AccountId" (invalid join)
            
            3. Field references:
               - Use exact field names from metadata
               - Fully qualify when using relationships
               - Include Id field for primary object
            
            4. Common SOQL patterns:
               - Current year: "CreatedDate = THIS_YEAR"
               - Today: "CreatedDate = TODAY"
               - This month: "CreatedDate = THIS_MONTH"
               - Custom date: "CreatedDate >= 2024-01-01"
            
            Build SELECT, FROM, WHERE clauses separately, then combine into full query.
            Ensure proper SOQL syntax throughout.
            """
            
            messages = [
                SystemMessage(content="You are an expert at building syntactically correct SOQL queries."),
                HumanMessage(content=soql_prompt)
            ]
            
            # Get structured SOQL build
            structured_llm = self.llm_provider.llm.with_structured_output(SOQLBuildResult)
            soql_build = await structured_llm.ainvoke(messages)
            soql_data = soql_build.dict()
            
            # Apply additional syntax corrections
            full_query = soql_data.get("full_query", "")
            corrected_query = self._correct_soql_syntax(full_query)
            
            # Update the result with corrected query
            soql_data["full_query"] = corrected_query
            
            # Build components for backward compatibility
            soql_components = {
                "select_clause": soql_data.get("select_clause", []),
                "from_clause": soql_data.get("from_clause", primary_object),
                "where_clause": soql_data.get("where_clause", ""),
                "relationships_used": soql_data.get("relationships_used", []),
                "full_query": corrected_query
            }
            
            return {
                "soql_components": soql_components,
                "partial_soql": corrected_query,
                "soql_build_result": soql_data,
                "current_agent": "soql_builder",
                "progress_messages": state["progress_messages"] + [
                    {
                        "step": "soql_building",
                        "message": "SOQL query built successfully",
                        "timestamp": datetime.now().isoformat()
                    }
                ]
            }
            
        except Exception as e:
            logger.error(f"Error in SOQL builder: {str(e)}")
            return {
                "error_state": {
                    "node": "soql_builder",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                },
                "current_agent": "error_handler"
            }
    
    async def _soql_validator_node(self, state: SalesforceAgentState, config: RunnableConfig) -> Dict[str, Any]:
        """Validate the built SOQL query"""
        try:
            # Ensure SalesforceTools is initialized
            await self._ensure_sf_tools_initialized()
            
            partial_soql = state.get("partial_soql", "")
            
            await adispatch_custom_event(
                "progress_update",
                {"step": "soql_validation", "message": "Validating SOQL query..."},
                config=config
            )
            
            # Use Salesforce tools to validate the query
            validation_result = await self.sf_tools.validate_soql(partial_soql)
            
            if validation_result["is_valid"]:
                return {
                    "final_soql": partial_soql,
                    "soql_validation_result": validation_result,
                    "current_agent": "soql_validator",
                    "progress_messages": state["progress_messages"] + [
                        {
                            "step": "soql_validation",
                            "message": "SOQL query validated successfully",
                            "timestamp": datetime.now().isoformat()
                        }
                    ]
                }
            else:
                # Query needs fixing
                return {
                    "soql_validation_result": validation_result,
                    "current_agent": "soql_validator",
                    "error_state": {
                        "node": "soql_validator",
                        "error": f"SOQL validation failed: {validation_result.get('error', 'Unknown error')}",
                        "timestamp": datetime.now().isoformat(),
                        "needs_rebuild": True
                    }
                }
            
        except Exception as e:
            logger.error(f"Error in SOQL validator: {str(e)}")
            return {
                "error_state": {
                    "node": "soql_validator",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                },
                "current_agent": "error_handler"
            }
    
    async def _soql_optimizer_node(self, state: SalesforceAgentState, config: RunnableConfig) -> Dict[str, Any]:
        """Optimize the SOQL query for performance"""
        try:
            final_soql = state.get("final_soql", "")
            
            await adispatch_custom_event(
                "progress_update",
                {"step": "soql_optimization", "message": "Optimizing SOQL query..."},
                config=config
            )
            
            # Use LLM to suggest optimizations
            optimization_prompt = f"""
            Review this SOQL query for optimization opportunities:
            {final_soql}
            
            Suggest optimizations for:
            1. Performance (selective filters, indexed fields)
            2. Readability and maintainability
            3. Best practices compliance
            4. Relationship query efficiency
            
            Return the optimized query and explanation of changes.
            """
            
            llm = self.llm_provider.llm
            response = await llm.ainvoke([HumanMessage(content=optimization_prompt)])
            
            response_text = response.content
            
            # Extract optimized query if provided
            optimized_match = re.search(r'```(?:sql|soql)?\s*(SELECT.*?)\s*```', response_text, re.DOTALL | re.IGNORECASE)
            if optimized_match:
                optimized_soql = optimized_match.group(1).strip()
            else:
                optimized_soql = final_soql  # Keep original if no optimization found
            
            return {
                "final_soql": optimized_soql,
                "current_agent": "soql_optimizer",
                "tool_results": {
                    **state.get("tool_results", {}),
                    "optimization": {
                        "original_query": final_soql,
                        "optimized_query": optimized_soql,
                        "explanation": response_text
                    }
                },
                "progress_messages": state["progress_messages"] + [
                    {
                        "step": "soql_optimization",
                        "message": "SOQL query optimized",
                        "timestamp": datetime.now().isoformat()
                    }
                ]
            }
            
        except Exception as e:
            logger.error(f"Error in SOQL optimizer: {str(e)}")
            # Return original query if optimization fails
            return {
                "final_soql": state.get("final_soql", ""),
                "current_agent": "soql_optimizer",
                "progress_messages": state["progress_messages"] + [
                    {
                        "step": "soql_optimization",
                        "message": "Optimization skipped due to error",
                        "timestamp": datetime.now().isoformat()
                    }
                ]
            }
    
    async def _response_generator_node(self, state: SalesforceAgentState, config: RunnableConfig) -> Dict[str, Any]:
        """Generate the final response with SOQL query and explanations"""
        try:
            await adispatch_custom_event(
                "progress_update",
                {"step": "response_generation", "message": "Generating final response..."},
                config=config
            )
            
            final_soql = state.get("final_soql", "")
            soql_components = state.get("soql_components", {})
            query_analysis = state.get("query_analysis", {})
            relationships = state.get("relationship_chain", [])
            optimization_result = state.get("tool_results", {}).get("optimization", {})
            
            # Generate comprehensive response
            response_data = {
                "success": True,
                "query": state["natural_language_query"],
                "soql_query": final_soql,
                "components": soql_components,
                "analysis": {
                    "query_type": query_analysis.get("query_type", "unknown"),
                    "complexity": query_analysis.get("complexity", "moderate"),
                    "objects_used": state.get("identified_objects", []),
                    "relationships_used": relationships
                },
                "metadata": {
                    "processing_steps": len(state.get("progress_messages", [])),
                    "tools_used": state.get("tools_used", []),
                    "timestamp": datetime.now().isoformat()
                }
            }
            
            if optimization_result:
                response_data["optimization"] = optimization_result
            
            # Generate explanation
            explanation_prompt = f"""
            Create a clear explanation for this SOQL query generation:
            
            Original Query: "{state['natural_language_query']}"
            Generated SOQL: {final_soql}
            Objects Used: {state.get('identified_objects', [])}
            Relationships: {relationships}
            
            Provide:
            1. Summary of what the query does
            2. Explanation of objects and fields used
            3. How relationships are handled
            4. Any important considerations
            """
            
            llm = self.llm_provider.llm
            explanation_response = await llm.ainvoke([HumanMessage(content=explanation_prompt)])
            
            response_data["explanation"] = explanation_response.content
            
            return {
                "final_response": response_data,
                "current_agent": "response_generator",
                "processing_metrics": {
                    "total_steps": len(state.get("progress_messages", [])),
                    "tools_used": len(state.get("tools_used", [])),
                    "objects_analyzed": len(state.get("identified_objects", [])),
                    "completion_time": datetime.now().isoformat()
                }
            }
            
        except Exception as e:
            logger.error(f"Error in response generator: {str(e)}")
            return {
                "error_state": {
                    "node": "response_generator",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                },
                "current_agent": "error_handler"
            }
    
    async def _error_handler_node(self, state: SalesforceAgentState, config: RunnableConfig) -> Dict[str, Any]:
        """Handle errors and provide recovery options"""
        try:
            error_state = state.get("error_state", {})
            retry_count = state.get("retry_count", 0)
            
            await adispatch_custom_event(
                "error_update",
                {"error": error_state, "retry_count": retry_count},
                config=config
            )
            
            # Generate error response
            error_response = {
                "success": False,
                "error": error_state.get("error", "Unknown error occurred"),
                "node": error_state.get("node", "unknown"),
                "retry_count": retry_count,
                "timestamp": error_state.get("timestamp", datetime.now().isoformat()),
                "recovery_suggestions": []
            }
            
            # Add recovery suggestions based on error type
            node = error_state.get("node", "")
            error_message = error_state.get("error", "").lower()
            
            if node == "object_identifier":
                error_response["recovery_suggestions"] = [
                    "Try rephrasing the query with more specific object names",
                    "Use standard Salesforce object names (Account, Contact, Opportunity, etc.)"
                ]
            elif node == "soql_validator":
                # Check for specific SOQL syntax errors
                if "unexpected token" in error_message and "year" in error_message:
                    error_response["recovery_suggestions"] = [
                        "SOQL doesn't support YEAR() function. Use CALENDAR_YEAR(field) = 2024 instead",
                        "Use THIS_YEAR, LAST_YEAR date literals instead of YEAR(TODAY())",
                        "For current year filtering: CreatedDate = THIS_YEAR"
                    ]
                elif "malformed" in error_message or "syntax" in error_message:
                    error_response["recovery_suggestions"] = [
                        "Check SOQL syntax - use SOQL functions, not SQL functions",
                        "Verify field names and object relationships are correct",
                        "For cross-object queries, use proper relationship syntax",
                        "Use date literals like TODAY, THIS_YEAR instead of functions"
                    ]
                else:
                    error_response["recovery_suggestions"] = [
                        "Check field names and object relationships",
                        "Verify that all referenced fields exist on the objects"
                    ]
            
            return {
                "final_response": error_response,
                "current_agent": "error_handler"
            }
            
        except Exception as e:
            logger.error(f"Error in error handler: {str(e)}")
            return {
                "final_response": {
                    "success": False,
                    "error": "Critical error in error handling",
                    "timestamp": datetime.now().isoformat()
                },
                "current_agent": "error_handler"
            }
    
    async def _chat_handler_node(self, state: SalesforceAgentState, config: RunnableConfig) -> Dict[str, Any]:
        """Handle general chat queries about Salesforce"""
        try:
            query = state["query"]
            
            # Use LLM to handle general Salesforce questions
            chat_prompt = f"""
            This is a general question about Salesforce: "{query}"
            
            Provide a helpful response about Salesforce concepts, best practices, or general information.
            If the user is asking for SOQL generation, suggest they rephrase as a more specific data query.
            """
            
            llm = self.llm_provider.llm
            response = await llm.ainvoke([HumanMessage(content=chat_prompt)])
            
            return {
                "final_response": {
                    "success": True,
                    "type": "chat",
                    "response": response.content,
                    "timestamp": datetime.now().isoformat()
                },
                "current_agent": "chat_handler"
            }
            
        except Exception as e:
            logger.error(f"Error in chat handler: {str(e)}")
            return {
                "error_state": {
                    "node": "chat_handler",
                    "error": str(e),
                    "timestamp": datetime.now().isoformat()
                },
                "current_agent": "error_handler"
            }
    
    # Routing functions
    def _route_initial_query(self, state: SalesforceAgentState) -> str:
        """Route initial query to appropriate handler"""
        query = state.get("query", "").lower()
        
        # Check if it's a SOQL generation request
        soql_indicators = ["query", "find", "get", "show", "list", "select", "where", "soql"]
        if any(indicator in query for indicator in soql_indicators):
            return "query_analyzer"
        
        # Check for connection issues
        if not state.get("sf_connection_id"):
            return "error_handler"
        
        # Default to chat for general questions
        return "chat_handler"
    
    def _route_after_analysis(self, state: SalesforceAgentState) -> str:
        """Route after query analysis"""
        error_state = state.get("error_state")
        if error_state:
            return "error_handler"
        
        query_analysis = state.get("query_analysis", {})
        complexity = query_analysis.get("complexity", "moderate")
        
        if complexity == "complex":
            return "step_decomposer"
        else:
            return "object_identifier"
    
    def _route_after_decomposition(self, state: SalesforceAgentState) -> str:
        """Route after step decomposition"""
        error_state = state.get("error_state")
        if error_state:
            return "error_handler"
        
        return "object_identifier"
    
    def _route_after_object_identification(self, state: SalesforceAgentState) -> str:
        """Route after object identification"""
        error_state = state.get("error_state")
        if error_state:
            return "error_handler"
        
        identified_objects = state.get("identified_objects", [])
        if not identified_objects:
            return "error_handler"
        
        return "metadata_fetcher"
    
    def _route_after_metadata_fetch(self, state: SalesforceAgentState) -> str:
        """Route after metadata fetching"""
        error_state = state.get("error_state")
        if error_state:
            return "error_handler"
        
        object_metadata = state.get("object_metadata", {})
        if not object_metadata:
            return "object_identifier"  # Re-try object identification
        
        return "field_analyzer"
    
    def _route_after_field_analysis(self, state: SalesforceAgentState) -> str:
        """Route after field analysis"""
        error_state = state.get("error_state")
        if error_state:
            return "error_handler"
        
        query_analysis = state.get("query_analysis", {})
        requires_relationships = query_analysis.get("requires_relationships", False)
        
        if requires_relationships:
            return "relationship_mapper"
        else:
            return "soql_builder"
    
    def _route_after_relationship_mapping(self, state: SalesforceAgentState) -> str:
        """Route after relationship mapping"""
        error_state = state.get("error_state")
        if error_state:
            return "error_handler"
        
        return "soql_builder"
    
    def _route_after_soql_building(self, state: SalesforceAgentState) -> str:
        """Route after SOQL building"""
        error_state = state.get("error_state")
        if error_state:
            return "error_handler"
        
        partial_soql = state.get("partial_soql")
        if not partial_soql:
            return "field_analyzer"  # Re-analyze fields
        
        return "soql_validator"
    
    def _route_after_validation(self, state: SalesforceAgentState) -> str:
        """Route after SOQL validation"""
        error_state = state.get("error_state")
        if error_state:
            needs_rebuild = error_state.get("needs_rebuild", False)
            if needs_rebuild:
                return "soql_builder"  # Rebuild the query
            return "error_handler"
        
        validation_result = state.get("soql_validation_result", {})
        if validation_result.get("is_valid", False):
            query_analysis = state.get("query_analysis", {})
            complexity = query_analysis.get("complexity", "moderate")
            
            if complexity == "complex":
                return "soql_optimizer"
            else:
                return "response_generator"  # Skip optimization for simple queries
        
        return "error_handler"
    
    # Public methods
    async def generate_soql(
        self,
        natural_language_query: str,
        thread_id: str,
        conversation_history: Optional[List[Dict[str, str]]] = None
    ) -> Dict[str, Any]:
        """Generate SOQL query from natural language input"""
        try:
            logger.info(f"Starting SOQL generation for query: {natural_language_query}")
            
            # Create config with thread ID
            config = {"configurable": {"thread_id": thread_id}}
            
            # Create initial state
            initial_state = SalesforceAgentState(
                messages=[HumanMessage(content=natural_language_query)],
                query=natural_language_query,
                natural_language_query=natural_language_query,
                sf_connection_id=self.sf_connection_id,
                conversation_history=conversation_history,
                query_analysis=None,
                decomposed_steps=None,
                current_step_index=None,
                step_results=None,
                identified_objects=None,
                object_metadata=None,
                required_fields=None,
                relationships=None,
                relationship_chain=None,
                soql_components=None,
                partial_soql=None,
                final_soql=None,
                soql_validation_result=None,
                tools_used=[],
                tool_results={},
                current_agent="query_analyzer",
                next_agent=None,
                context=None,
                progress_messages=[],
                error_state=None,
                retry_count=0,
                final_response=None,
                processing_metrics=None
            )
            
            # Execute the graph
            result = await self.graph.ainvoke(initial_state, config)
            
            final_response = result.get("final_response", {})
            processing_metrics = result.get("processing_metrics", {})
            
            return {
                "status": "success" if final_response.get("success", False) else "error",
                "result": final_response,
                "metrics": processing_metrics,
                "thread_id": thread_id
            }
            
        except Exception as e:
            error_msg = f"Error in SOQL generation: {str(e)}"
            logger.error(error_msg)
            return {
                "status": "error",
                "error": error_msg,
                "thread_id": thread_id,
                "timestamp": datetime.now().isoformat()
            }
    
    async def generate_soql_stream(
        self,
        natural_language_query: str,
        thread_id: str,
        conversation_history: Optional[List[Dict[str, str]]] = None
    ):
        """Generate SOQL query with streaming updates"""
        try:
            logger.info(f"Starting streaming SOQL generation for query: {natural_language_query}")
            
            # Create config with thread ID
            config = {"configurable": {"thread_id": thread_id}}
            
            # Create initial state
            initial_state = SalesforceAgentState(
                messages=[HumanMessage(content=natural_language_query)],
                query=natural_language_query,
                natural_language_query=natural_language_query,
                sf_connection_id=self.sf_connection_id,
                conversation_history=conversation_history,
                query_analysis=None,
                decomposed_steps=None,
                current_step_index=None,
                step_results=None,
                identified_objects=None,
                object_metadata=None,
                required_fields=None,
                relationships=None,
                relationship_chain=None,
                soql_components=None,
                partial_soql=None,
                final_soql=None,
                soql_validation_result=None,
                tools_used=[],
                tool_results={},
                current_agent="query_analyzer",
                next_agent=None,
                context=None,
                progress_messages=[],
                error_state=None,
                retry_count=0,
                final_response=None,
                processing_metrics=None
            )
            
            # Stream the execution
            async for chunk in self.graph.astream(initial_state, config):
                yield chunk
                
        except Exception as e:
            error_msg = f"Error in streaming SOQL generation: {str(e)}"
            logger.error(error_msg)
            yield {
                "error": error_msg,
                "timestamp": datetime.now().isoformat()
            }
    
    async def reset_chat(self, thread_id: str) -> Dict[str, Any]:
        """Reset the chat state and clear LangGraph memory for the thread"""
        try:
            logger.info(f"Resetting Salesforce SOQL chat state for thread: {thread_id}")
            
            # Create config with thread ID
            config = {"configurable": {"thread_id": thread_id}}
            
            # Create empty initial state to reset the memory
            empty_state = SalesforceAgentState(
                messages=[],
                query="",
                natural_language_query="",
                sf_connection_id=self.sf_connection_id,
                conversation_history=None,
                query_analysis=None,
                decomposed_steps=None,
                current_step_index=None,
                step_results=None,
                identified_objects=None,
                object_metadata=None,
                required_fields=None,
                relationships=None,
                relationship_chain=None,
                soql_components=None,
                partial_soql=None,
                final_soql=None,
                soql_validation_result=None,
                tools_used=[],
                tool_results={},
                current_agent="query_analyzer",
                next_agent=None,
                context=None,
                progress_messages=[],
                error_state=None,
                retry_count=0,
                final_response=None,
                processing_metrics={"reset_time": datetime.now().isoformat()}
            )
            
            # Reset the graph state for this thread
            if self.graph:
                await self.graph.ainvoke(empty_state, config)
                logger.info(f"Graph state reset successfully for thread: {thread_id}")
            
            return {
                "status": "success",
                "message": f"Salesforce SOQL chat state reset for connection: {self.sf_connection_id}",
                "thread_id": thread_id,
                "reset_time": datetime.now().isoformat()
            }
            
        except Exception as e:
            error_msg = f"Error resetting Salesforce SOQL chat state: {str(e)}"
            logger.error(error_msg)
            return {
                "status": "error",
                "message": error_msg,
                "thread_id": thread_id
            }

def create_salesforce_soql_agent(sf_connection_id: str, sf_tools: Optional['SalesforceTools'] = None) -> SalesforceSOQLAgent:
    """Factory function to create a Salesforce SOQL agent"""
    return SalesforceSOQLAgent(sf_connection_id, sf_tools)
