"""A2A protocol package — Agent Cards, JSON-RPC 2.0 server, and client."""

from .agent_cards import get_card
from .client import A2AClient
from .server import router as a2a_router

__all__ = ["a2a_router", "A2AClient", "get_card"]
