from typing import Any, Optional
from datetime import datetime
import json
import logging


def log_agent_step(agent_name: str, details: str = None):
    """Utility function to log agent steps with timestamp"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"\n🤖 [{timestamp}] Agent: {agent_name}")
    if details:
        print(f"📝 Details: {details}")
    print("-" * 50)


def log_state_update(state_key: str, value: Any):
    """Utility function to log state updates"""
    print(f"🔄 State Update: {state_key}")
    if isinstance(value, dict):
        print(json.dumps(value, indent=2))
    else:
        print(str(value)[:200] + "..." if len(str(value)) > 200 else str(value))
    print("-" * 30)
