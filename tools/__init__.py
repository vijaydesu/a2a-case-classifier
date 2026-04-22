"""Tools package — LangChain BaseTool implementations for Salesforce integration.

Two Salesforce connectivity modes:
  SalesforceHeadless360Tool — direct OAuth 2.0 REST (always available)
  SalesforceMCPTool         — Headless 360 MCP server (preferred when SF_MCP_HTTP_URL is set)
"""

from .case_enrichment_tool import CaseEnrichmentTool
from .label_writer_tool import LabelWriterTool
from .salesforce_mcp_tool import SalesforceMCPTool
from .salesforce_tool import SalesforceHeadless360Tool

__all__ = [
    "SalesforceHeadless360Tool",
    "SalesforceMCPTool",
    "CaseEnrichmentTool",
    "LabelWriterTool",
]
