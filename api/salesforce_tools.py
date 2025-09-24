# api/salesforce_tools.py
import os
import json
import logging
from typing import Dict, List, Optional, Any, Union
from datetime import datetime, timedelta
import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading

from fastapi import HTTPException
from simple_salesforce import Salesforce
from simple_salesforce.exceptions import SalesforceError, SalesforceAuthenticationFailed
from pydantic import BaseModel, Field
from langchain_core.tools import tool

logger = logging.getLogger(__name__)


class SalesforceConnectionConfig(BaseModel):
    """Configuration for Salesforce connection"""
    
    auth_type: str = Field(..., description="Authentication type: username_password, oauth2, jwt")
    username: Optional[str] = None
    password: Optional[str] = None
    security_token: Optional[str] = None
    domain: Optional[str] = Field(default="login", description="Salesforce domain (login, test)")
    client_id: Optional[str] = None
    client_secret: Optional[str] = None
    access_token: Optional[str] = None
    instance_url: Optional[str] = None
    refresh_token: Optional[str] = None
    private_key: Optional[str] = None
    subject: Optional[str] = None
    sandbox: bool = Field(default=False, description="Whether this is a sandbox org")


class SalesforceObjectMetadata(BaseModel):
    """Salesforce object metadata model"""
    
    name: str
    label: str
    labelPlural: str
    keyPrefix: Optional[str]
    custom: bool
    createable: bool
    deletable: bool
    queryable: bool
    updateable: bool
    searchable: bool
    retrieveable: bool
    mergeable: bool
    replicateable: bool
    triggerable: bool
    undeletable: bool
    recordTypeInfos: List[Dict[str, Any]]
    childRelationships: List[Dict[str, Any]]
    fields: List[Dict[str, Any]]


class SalesforceFieldMetadata(BaseModel):
    """Salesforce field metadata model"""
    
    name: str
    label: str
    type: str
    length: Optional[int]
    precision: Optional[int]
    scale: Optional[int]
    custom: bool
    nillable: bool
    createable: bool
    updateable: bool
    unique: bool
    calculated: bool
    autoNumber: bool
    defaultValue: Optional[Any]
    picklistValues: List[Dict[str, Any]]
    referenceTo: List[str]
    relationshipName: Optional[str]
    relationshipOrder: Optional[int]
    restrictedPicklist: bool
    soapType: str
    sortable: bool
    filterable: bool
    groupable: bool
    dependentPicklist: bool
    controllerName: Optional[str]
    externalId: bool
    idLookup: bool
    nameField: bool
    namePointing: bool


class SalesforceRelationshipInfo(BaseModel):
    """Salesforce relationship information model"""
    
    relationshipName: str
    childSObject: str
    field: str
    deprecatedAndHidden: bool
    cascadeDelete: bool
    restrictedDelete: bool


class SalesforceTools:
    """Production-ready Salesforce API tools using simple-salesforce"""
    
    def __init__(self, connection_config: Optional[SalesforceConnectionConfig] = None):
        """Initialize Salesforce tools with connection configuration"""
        self.connection_config = connection_config
        self.sf_client: Optional[Salesforce] = None
        self.metadata_cache: Dict[str, Any] = {}
        self.cache_expiry: Dict[str, datetime] = {}
        self.cache_duration = timedelta(hours=1)  # Cache for 1 hour
        self.executor = ThreadPoolExecutor(max_workers=10)
        self._connection_lock = threading.Lock()
        
    async def connect(self, config: SalesforceConnectionConfig) -> Dict[str, Any]:
        """Establish connection to Salesforce org"""
        try:
            self.connection_config = config
            
            # Run connection in thread pool to avoid blocking
            loop = asyncio.get_event_loop()
            self.sf_client = await loop.run_in_executor(
                self.executor, 
                self._create_salesforce_connection, 
                config
            )
            
            # Test connection by getting org info
            org_info = await self._get_org_info()
            
            logger.info(f"Successfully connected to Salesforce org: {org_info.get('Name', 'Unknown')}")
            
            return {
                "status": "success",
                "message": "Successfully connected to Salesforce",
                "org_info": org_info,
                "connection_id": self._generate_connection_id()
            }
            
        except SalesforceAuthenticationFailed as e:
            logger.error(f"Salesforce authentication failed: {str(e)}")
            raise HTTPException(
                status_code=401,
                detail=f"Salesforce authentication failed: {str(e)}"
            )
        except SalesforceError as e:
            logger.error(f"Salesforce API error: {str(e)}")
            raise HTTPException(
                status_code=400,
                detail=f"Salesforce API error: {str(e)}"
            )
        except Exception as e:
            logger.error(f"Unexpected error connecting to Salesforce: {str(e)}")
            raise HTTPException(
                status_code=500,
                detail=f"Failed to connect to Salesforce: {str(e)}"
            )
    
    def _create_salesforce_connection(self, config: SalesforceConnectionConfig) -> Salesforce:
        """Create Salesforce connection based on auth type"""
        
        if config.auth_type == "username_password":
            if not all([config.username, config.password]):
                raise ValueError("Username and password are required for username_password auth")
            
            # Determine the correct domain for sandbox
            if config.sandbox or 'sandbox' in config.username.lower():
                domain = "test"
                logger.info(f"Using sandbox domain 'test' (sandbox={config.sandbox}, username contains sandbox: {'sandbox' in config.username.lower()})")
            else:
                domain = config.domain or "login"
                logger.info(f"Using production domain '{domain}' (sandbox={config.sandbox})")
            
            sf_kwargs = {
                "username": config.username,
                "password": config.password,
                "domain": domain
            }
            
            if config.security_token:
                sf_kwargs["security_token"] = config.security_token
                
            logger.info(f"Attempting Salesforce connection with username: {config.username}, domain: {domain}, has_token: {bool(config.security_token)}")
                
        elif config.auth_type == "oauth2":
            if not all([config.access_token, config.instance_url]):
                raise ValueError("Access token and instance URL are required for OAuth2 auth")
            
            sf_kwargs = {
                "session_id": config.access_token,
                "instance": config.instance_url
            }
            
        elif config.auth_type == "jwt":
            if not all([config.client_id, config.private_key, config.subject]):
                raise ValueError("Client ID, private key, and subject are required for JWT auth")
            
            sf_kwargs = {
                "username": config.subject,
                "client_id": config.client_id,
                "private_key": config.private_key,
                "domain": config.domain or "login"
            }
            
        else:
            raise ValueError(f"Unsupported auth type: {config.auth_type}")
        
        return Salesforce(**sf_kwargs)
    
    def _generate_connection_id(self) -> str:
        """Generate unique connection ID"""
        import uuid
        return str(uuid.uuid4())
    
    async def _get_org_info(self) -> Dict[str, Any]:
        """Get organization information"""
        if not self.sf_client:
            raise ValueError("No active Salesforce connection")
        
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            self.executor,
            lambda: self.sf_client.query("SELECT Id, Name, InstanceName, OrganizationType, IsSandbox FROM Organization LIMIT 1")
        )
        
        if result["records"]:
            return result["records"][0]
        return {}
    
    def _is_cache_valid(self, cache_key: str) -> bool:
        """Check if cache entry is still valid"""
        if cache_key not in self.cache_expiry:
            return False
        return datetime.now() < self.cache_expiry[cache_key]
    
    def _set_cache(self, cache_key: str, data: Any) -> None:
        """Set cache entry with expiry"""
        self.metadata_cache[cache_key] = data
        self.cache_expiry[cache_key] = datetime.now() + self.cache_duration
    
    async def get_all_objects(self, include_custom: bool = True, include_standard: bool = True) -> List[Dict[str, Any]]:
        """Get all Salesforce objects with basic metadata"""
        if not self.sf_client:
            raise ValueError("No active Salesforce connection")
        
        cache_key = f"all_objects_{include_custom}_{include_standard}"
        
        if self._is_cache_valid(cache_key):
            logger.info("Returning cached objects metadata")
            return self.metadata_cache[cache_key]
        
        try:
            loop = asyncio.get_event_loop()
            describe_result = await loop.run_in_executor(
                self.executor,
                lambda: self.sf_client.describe()
            )
            
            objects_list = []
            for sobject in describe_result["sobjects"]:
                # Filter based on custom/standard preference
                if sobject["custom"] and not include_custom:
                    continue
                if not sobject["custom"] and not include_standard:
                    continue
                
                objects_list.append({
                    "name": sobject["name"],
                    "label": sobject["label"],
                    "labelPlural": sobject["labelPlural"],
                    "keyPrefix": sobject.get("keyPrefix"),
                    "custom": sobject["custom"],
                    "createable": sobject["createable"],
                    "deletable": sobject["deletable"],
                    "queryable": sobject["queryable"],
                    "updateable": sobject["updateable"],
                    "searchable": sobject["searchable"],
                    "retrieveable": sobject["retrieveable"],
                    "mergeable": sobject["mergeable"],
                    "replicateable": sobject["replicateable"],
                    "triggerable": sobject["triggerable"],
                    "undeletable": sobject["undeletable"],
                    "lastModifiedDate": sobject.get("lastModifiedDate"),
                    "createdDate": sobject.get("createdDate")
                })
            
            # Sort objects: custom objects first, then alphabetically
            objects_list.sort(key=lambda x: (not x["custom"], x["label"]))
            
            self._set_cache(cache_key, objects_list)
            logger.info(f"Retrieved {len(objects_list)} Salesforce objects")
            
            return objects_list
            
        except Exception as e:
            logger.error(f"Error retrieving Salesforce objects: {str(e)}")
            raise
    
    async def get_object_describe(self, object_name: str) -> Dict[str, Any]:
        """Get detailed metadata for a specific Salesforce object"""
        if not self.sf_client:
            raise ValueError("No active Salesforce connection")
        
        cache_key = f"object_describe_{object_name}"
        
        if self._is_cache_valid(cache_key):
            logger.info(f"Returning cached describe for {object_name}")
            return self.metadata_cache[cache_key]
        
        try:
            loop = asyncio.get_event_loop()
            describe_result = await loop.run_in_executor(
                self.executor,
                lambda: getattr(self.sf_client, object_name).describe()
            )
            
            self._set_cache(cache_key, describe_result)
            logger.info(f"Retrieved describe metadata for {object_name}")
            
            return describe_result
            
        except Exception as e:
            logger.error(f"Error describing object {object_name}: {str(e)}")
            raise
    
    async def get_object_fields(self, object_name: str) -> List[Dict[str, Any]]:
        """Get all fields for a specific Salesforce object"""
        describe_result = await self.get_object_describe(object_name)
        
        fields_list = []
        for field in describe_result.get("fields", []):
            fields_list.append({
                "name": field["name"],
                "label": field["label"],
                "type": field["type"],
                "length": field.get("length"),
                "precision": field.get("precision"),
                "scale": field.get("scale"),
                "custom": field["custom"],
                "nillable": field["nillable"],
                "createable": field["createable"],
                "updateable": field["updateable"],
                "unique": field["unique"],
                "calculated": field["calculated"],
                "autoNumber": field["autoNumber"],
                "defaultValue": field.get("defaultValue"),
                "picklistValues": field.get("picklistValues", []),
                "referenceTo": field.get("referenceTo", []),
                "relationshipName": field.get("relationshipName"),
                "relationshipOrder": field.get("relationshipOrder"),
                "restrictedPicklist": field.get("restrictedPicklist", False),
                "soapType": field["soapType"],
                "sortable": field["sortable"],
                "filterable": field["filterable"],
                "groupable": field["groupable"],
                "dependentPicklist": field.get("dependentPicklist", False),
                "controllerName": field.get("controllerName"),
                "externalId": field["externalId"],
                "idLookup": field["idLookup"],
                "nameField": field["nameField"],
                "namePointing": field["namePointing"]
            })
        
        # Sort fields: standard fields first, then custom fields, both alphabetically
        fields_list.sort(key=lambda x: (x["custom"], x["label"]))
        
        logger.info(f"Retrieved {len(fields_list)} fields for {object_name}")
        return fields_list
    
    async def get_object_relationships(self, object_name: str) -> Dict[str, List[Dict[str, Any]]]:
        """Get relationship information for a specific object"""
        describe_result = await self.get_object_describe(object_name)
        
        relationships = {
            "parent_relationships": [],  # Lookup/Master-Detail fields pointing to other objects
            "child_relationships": []    # Other objects pointing to this object
        }
        
        # Parent relationships (fields in this object that reference other objects)
        for field in describe_result.get("fields", []):
            if field.get("referenceTo") and field.get("relationshipName"):
                relationships["parent_relationships"].append({
                    "fieldName": field["name"],
                    "fieldLabel": field["label"],
                    "relationshipName": field["relationshipName"],
                    "referenceTo": field["referenceTo"],
                    "relationshipType": "lookup" if field["nillable"] else "master_detail",
                    "cascadeDelete": not field["nillable"]  # Master-detail has cascade delete
                })
        
        # Child relationships (other objects pointing to this object)
        for relationship in describe_result.get("childRelationships", []):
            if not relationship.get("deprecatedAndHidden", False):
                relationships["child_relationships"].append({
                    "relationshipName": relationship.get("relationshipName"),
                    "childSObject": relationship["childSObject"],
                    "field": relationship["field"],
                    "cascadeDelete": relationship.get("cascadeDelete", False),
                    "restrictedDelete": relationship.get("restrictedDelete", False)
                })
        
        logger.info(f"Retrieved relationships for {object_name}: "
                   f"{len(relationships['parent_relationships'])} parent, "
                   f"{len(relationships['child_relationships'])} child")
        
        return relationships
    
    async def validate_soql_query(self, soql_query: str) -> Dict[str, Any]:
        """Validate SOQL query syntax and return validation result"""
        if not self.sf_client:
            raise ValueError("No active Salesforce connection")
        
        try:
            # Add LIMIT 0 to avoid returning data, just validate syntax
            validation_query = f"{soql_query.rstrip(';')} LIMIT 0"
            
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                self.executor,
                lambda: self.sf_client.query(validation_query)
            )
            
            return {
                "is_valid": True,
                "valid": True,  # Keep for backward compatibility
                "message": "SOQL query is valid",
                "totalSize": result.get("totalSize", 0)
            }
            
        except SalesforceError as e:
            error_message = str(e)
            return {
                "is_valid": False,
                "valid": False,  # Keep for backward compatibility
                "message": f"SOQL validation error: {error_message}",
                "error": error_message,
                "error_code": getattr(e, 'status', None)
            }
        except Exception as e:
            return {
                "is_valid": False,
                "valid": False,  # Keep for backward compatibility
                "message": f"Unexpected validation error: {str(e)}",
                "error": str(e)
            }

    # Method aliases for SOQL agent compatibility
    async def get_relationships(self, object_name: str) -> Dict[str, List[Dict[str, Any]]]:
        """Alias for get_object_relationships for SOQL agent compatibility"""
        return await self.get_object_relationships(object_name)
    
    async def validate_soql(self, soql_query: str) -> Dict[str, Any]:
        """Alias for validate_soql_query for SOQL agent compatibility"""
        return await self.validate_soql_query(soql_query)
    
    async def execute_soql_query(self, soql_query: str, limit: int = 100) -> Dict[str, Any]:
        """Execute SOQL query and return results"""
        if not self.sf_client:
            raise ValueError("No active Salesforce connection")
        
        try:
            # Add LIMIT if not present
            if "LIMIT" not in soql_query.upper():
                soql_query = f"{soql_query.rstrip(';')} LIMIT {limit}"
            
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                self.executor,
                lambda: self.sf_client.query(soql_query)
            )
            
            return {
                "success": True,
                "totalSize": result["totalSize"],
                "done": result["done"],
                "records": result["records"],
                "nextRecordsUrl": result.get("nextRecordsUrl"),
                "query": soql_query
            }
            
        except SalesforceError as e:
            logger.error(f"SOQL execution error: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "query": soql_query
            }
        except Exception as e:
            logger.error(f"Unexpected error executing SOQL: {str(e)}")
            return {
                "success": False,
                "error": f"Unexpected error: {str(e)}",
                "query": soql_query
            }
    
    async def get_picklist_values(self, object_name: str, field_name: str) -> List[Dict[str, Any]]:
        """Get picklist values for a specific field"""
        fields = await self.get_object_fields(object_name)
        
        for field in fields:
            if field["name"] == field_name:
                return field.get("picklistValues", [])
        
        raise ValueError(f"Field {field_name} not found in object {object_name}")
    
    async def search_objects(self, search_term: str, include_custom: bool = True) -> List[Dict[str, Any]]:
        """Search for objects by name or label"""
        all_objects = await self.get_all_objects(include_custom=include_custom)
        
        search_term_lower = search_term.lower()
        matching_objects = []
        
        for obj in all_objects:
            if (search_term_lower in obj["name"].lower() or 
                search_term_lower in obj["label"].lower() or
                search_term_lower in obj["labelPlural"].lower()):
                matching_objects.append(obj)
        
        return matching_objects
    
    async def search_fields(self, object_name: str, search_term: str) -> List[Dict[str, Any]]:
        """Search for fields within an object by name or label"""
        all_fields = await self.get_object_fields(object_name)
        
        search_term_lower = search_term.lower()
        matching_fields = []
        
        for field in all_fields:
            if (search_term_lower in field["name"].lower() or 
                search_term_lower in field["label"].lower()):
                matching_fields.append(field)
        
        return matching_fields
    
    async def disconnect(self) -> Dict[str, Any]:
        """Clean up connection and resources"""
        try:
            # Clear cache
            self.metadata_cache.clear()
            self.cache_expiry.clear()
            
            # Close connection
            self.sf_client = None
            self.connection_config = None
            
            # Shutdown executor
            self.executor.shutdown(wait=False)
            
            logger.info("Salesforce connection disconnected successfully")
            
            return {
                "status": "success",
                "message": "Disconnected from Salesforce"
            }
            
        except Exception as e:
            logger.error(f"Error disconnecting from Salesforce: {str(e)}")
            return {
                "status": "error",
                "message": f"Error disconnecting: {str(e)}"
            }
    
    async def connect_with_auth(self, auth_data: Dict[str, Any]) -> Dict[str, Any]:
        """Connect to Salesforce using provided authentication data"""
        try:
            # Create connection config from auth data
            config = SalesforceConnectionConfig(**auth_data)
            
            # Establish connection
            result = await self.connect(config)
            
            if result["status"] == "success":
                # Get additional org and user info
                org_info = await self._get_org_info()
                user_info = await self._get_user_info()
                
                return {
                    "success": True,
                    "org_info": org_info,
                    "user_info": user_info,
                    "instance_url": getattr(self.sf_client, 'sf_instance', None),
                    "version": getattr(self.sf_client, 'sf_version', None),
                    "message": "Successfully connected to Salesforce"
                }
            else:
                return {
                    "success": False,
                    "error": result.get("message", "Failed to connect")
                }
                
        except Exception as e:
            logger.error(f"Error in connect_with_auth: {str(e)}")
            return {
                "success": False,
                "error": str(e)
            }
    
    async def _get_user_info(self) -> Dict[str, Any]:
        """Get current user information"""
        if not self.sf_client:
            raise ValueError("No active Salesforce connection")
        
        try:
            loop = asyncio.get_event_loop()
            
            # Use the connection config username to get user info (most reliable)
            if hasattr(self, 'connection_config') and self.connection_config and self.connection_config.username:
                result = await loop.run_in_executor(
                    self.executor,
                    lambda: self.sf_client.query(f"SELECT Id, Name, Email, Username, Profile.Name FROM User WHERE Username = '{self.connection_config.username}' LIMIT 1")
                )
                if result["records"]:
                    return result["records"][0]
            
            # Fallback: try to get current user info using identity URL
            try:
                identity_info = await loop.run_in_executor(
                    self.executor,
                    lambda: self.sf_client.restful('identity/')
                )
                if identity_info:
                    # Extract user ID from identity and query User object
                    user_id = identity_info.get('user_id', '').split('/')[-1]
                    if user_id:
                        result = await loop.run_in_executor(
                            self.executor,
                            lambda: self.sf_client.query(f"SELECT Id, Name, Email, Username, Profile.Name FROM User WHERE Id = '{user_id}' LIMIT 1")
                        )
                        if result["records"]:
                            return result["records"][0]
            except:
                pass
                
            # If all else fails, return empty dict (connection still works)
            return {}
            
        except Exception as e:
            logger.warning(f"Could not get user info: {str(e)}")
            return {}
    
    async def health_check(self) -> Dict[str, Any]:
        """Check connection health and session status"""
        if not self.sf_client:
            return {
                "is_active": False,
                "error": "No active connection"
            }
        
        try:
            # Try a simple query to check if connection is alive
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(
                self.executor,
                lambda: self.sf_client.query("SELECT Id FROM Organization LIMIT 1")
            )
            
            return {
                "is_active": True,
                "last_checked": datetime.now().isoformat(),
                "session_expires": None  # simple-salesforce doesn't expose this directly
            }
            
        except Exception as e:
            logger.warning(f"Health check failed: {str(e)}")
            return {
                "is_active": False,
                "error": str(e),
                "last_checked": datetime.now().isoformat()
            }
    
    async def get_org_limits(self) -> Dict[str, Any]:
        """Get organization limits information"""
        if not self.sf_client:
            raise ValueError("No active Salesforce connection")
        
        try:
            loop = asyncio.get_event_loop()
            limits = await loop.run_in_executor(
                self.executor,
                lambda: self.sf_client.limits()
            )
            
            return limits
            
        except Exception as e:
            logger.warning(f"Could not get org limits: {str(e)}")
            return {}
    
    async def get_standard_objects(self) -> List[Dict[str, Any]]:
        """Get standard Salesforce objects only"""
        all_objects = await self.get_all_objects()
        return [obj for obj in all_objects if not obj.get("custom", False)]
    
    async def get_custom_objects(self) -> List[Dict[str, Any]]:
        """Get custom Salesforce objects only"""
        all_objects = await self.get_all_objects()
        return [obj for obj in all_objects if obj.get("custom", False)]
    
    async def get_record_types(self, object_name: str) -> List[Dict[str, Any]]:
        """Get record types for a specific object"""
        if not self.sf_client:
            raise ValueError("No active Salesforce connection")
        
        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                self.executor,
                lambda: self.sf_client.query(f"""
                    SELECT Id, Name, DeveloperName, Description, IsActive, 
                           BusinessProcessId, SobjectType
                    FROM RecordType 
                    WHERE SobjectType = '{object_name}'
                    ORDER BY Name
                """)
            )
            
            return result.get("records", [])
            
        except Exception as e:
            logger.warning(f"Could not get record types for {object_name}: {str(e)}")
            return []
    
    async def get_validation_rules(self, object_name: str) -> List[Dict[str, Any]]:
        """Get validation rules for a specific object"""
        if not self.sf_client:
            raise ValueError("No active Salesforce connection")
        
        try:
            # Note: Validation rules are typically accessed via Metadata API
            # This is a simplified approach using Tooling API
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                self.executor,
                lambda: self.sf_client.query(f"""
                    SELECT Id, ValidationName, ErrorMessage, Active, 
                           ErrorDisplayField, EntityDefinitionId
                    FROM ValidationRule 
                    WHERE EntityDefinition.QualifiedApiName = '{object_name}'
                """)
            )
            
            return result.get("records", [])
            
        except Exception as e:
            logger.warning(f"Could not get validation rules for {object_name}: {str(e)}")
            return []
    
    async def export_metadata(
        self, 
        export_type: str,
        object_names: Optional[List[str]] = None,
        format: str = "json",
        include_system_fields: bool = False
    ) -> Dict[str, Any]:
        """Export Salesforce metadata"""
        if not self.sf_client:
            raise ValueError("No active Salesforce connection")
        
        try:
            export_data = {}
            
            if export_type in ["objects", "all"]:
                if object_names:
                    objects_data = []
                    for obj_name in object_names:
                        obj_data = await self.get_object_describe(obj_name)
                        objects_data.append(obj_data)
                    export_data["objects"] = objects_data
                else:
                    export_data["objects"] = await self.get_all_objects()
            
            if export_type in ["fields", "all"]:
                fields_data = {}
                target_objects = object_names or [obj["name"] for obj in await self.get_all_objects()[:10]]  # Limit for performance
                
                for obj_name in target_objects:
                    try:
                        fields = await self.get_object_fields(obj_name)
                        if not include_system_fields:
                            fields = [f for f in fields if not f.get("name", "").endswith("__c") or f.get("custom", False)]
                        fields_data[obj_name] = fields
                    except:
                        continue
                
                export_data["fields"] = fields_data
            
            if export_type in ["relationships", "all"]:
                relationships_data = {}
                target_objects = object_names or [obj["name"] for obj in await self.get_all_objects()[:10]]  # Limit for performance
                
                for obj_name in target_objects:
                    try:
                        relationships = await self.get_relationships(obj_name)
                        relationships_data[obj_name] = relationships
                    except:
                        continue
                
                export_data["relationships"] = relationships_data
            
            return {
                "success": True,
                "data": export_data,
                "record_count": len(export_data),
                "export_type": export_type,
                "timestamp": datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error exporting metadata: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "timestamp": datetime.now().isoformat()
            }
