"""Domain exception hierarchy for the Graph RAG application."""


class GraphRAGError(Exception):
    """Base exception for all expected application failures."""


class ConfigurationError(GraphRAGError):
    """Raised when application configuration is invalid."""


class MissingAPIKeyError(ConfigurationError):
    """Raised when the selected provider's API key is missing."""


class InputLoadError(GraphRAGError):
    """Raised when source input cannot be loaded or validated."""


class ExtractionError(GraphRAGError):
    """Raised when graph extraction fails or yields no graph."""


class AnswerError(GraphRAGError):
    """Raised when the answer model fails."""


class GraphLoadError(GraphRAGError):
    """Raised when a saved graph JSON file is invalid."""


class Neo4jError(GraphRAGError):
    """Raised when the optional Neo4j integration fails."""
