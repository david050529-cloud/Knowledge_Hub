"""Application-specific exceptions."""


class KnowledgeHubError(Exception):
    """Base class for expected, user-facing errors."""


class ConfigError(KnowledgeHubError):
    """Invalid or incomplete configuration."""


class PrivacyError(KnowledgeHubError):
    """A network request was blocked by the local-only privacy policy."""


class PDFExtractionError(KnowledgeHubError):
    """A PDF could not be read as text."""


class LLMError(KnowledgeHubError):
    """The language-model endpoint failed."""


class LLMResponseError(LLMError):
    """The language model returned content that is not usable JSON."""


class EmbeddingError(KnowledgeHubError):
    """The embedding endpoint failed."""


class RetrievalError(KnowledgeHubError):
    """A search could not be performed."""


class NotFoundError(KnowledgeHubError):
    """A requested record does not exist."""
