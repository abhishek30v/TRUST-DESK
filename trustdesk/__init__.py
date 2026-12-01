"""TrustDesk - Evidence-graded agentic RAG assistant for enterprise IT support."""

# Corporate networks (e.g. Zscaler) re-sign HTTPS traffic with a company root
# certificate that Windows/macOS trust but Python's bundled CA list does not.
# `truststore` makes Python use the operating-system certificate store, so
# calls to Anthropic, Pinecone and Tavily work behind such proxies too.
try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:  # optional - fine on networks without SSL inspection
    pass

from trustdesk.config import Settings

__all__ = ["Settings"]
__version__ = "1.0.0"
