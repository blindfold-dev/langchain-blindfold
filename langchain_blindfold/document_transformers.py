"""LangChain DocumentTransformer for Blindfold PII protection.

Transforms Document objects by detecting and protecting PII in page_content
before indexing into vector stores or processing in RAG pipelines.
"""

import os
from typing import Any, Dict, List, Optional, Sequence

from langchain_core.documents import BaseDocumentTransformer, Document

VALID_PII_METHODS = ("tokenize", "redact", "mask", "hash", "synthesize", "encrypt")


class BlindfoldPIITransformer(BaseDocumentTransformer):
    """Protects PII in LangChain Documents using the Blindfold API.

    Transforms document ``page_content`` by applying a PII protection method
    (tokenize, redact, mask, hash, synthesize, or encrypt). When using
    ``tokenize``, the token mapping is stored in ``doc.metadata["blindfold_mapping"]``
    so you can reverse it later.

    Parameters
    ----------
    api_key : str, optional
        Blindfold API key. Falls back to ``BLINDFOLD_API_KEY`` env var.
    region : str, optional
        ``"eu"`` or ``"us"`` for data residency.
    policy : str
        Detection policy (``basic``, ``gdpr_eu``, ``hipaa_us``, ``pci_dss``, ``strict``).
    pii_method : str
        Protection method: ``tokenize``, ``redact``, ``mask``, ``hash``,
        ``synthesize``, or ``encrypt``.
    entities : list[str], optional
        Specific entity types to detect.
    score_threshold : float, optional
        Confidence threshold (0.0-1.0).

    Examples
    --------
    >>> from langchain_blindfold import BlindfoldPIITransformer
    >>> from langchain_core.documents import Document
    >>> transformer = BlindfoldPIITransformer(pii_method="redact", policy="hipaa_us")
    >>> docs = [Document(page_content="Patient John Smith, SSN 123-45-6789")]
    >>> safe_docs = transformer.transform_documents(docs)
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        region: Optional[str] = None,
        policy: str = "basic",
        pii_method: str = "tokenize",
        entities: Optional[List[str]] = None,
        score_threshold: Optional[float] = None,
    ) -> None:
        if pii_method not in VALID_PII_METHODS:
            raise ValueError(
                f"pii_method must be one of {VALID_PII_METHODS}, got '{pii_method}'"
            )

        self._api_key = api_key or os.environ.get("BLINDFOLD_API_KEY")
        self._region = region
        self._policy = policy
        self._pii_method = pii_method
        self._entities = entities
        self._score_threshold = score_threshold
        self._client: Any = None

    def _get_client(self) -> Any:
        """Lazy-initialize the Blindfold client."""
        if self._client is None:
            from blindfold import Blindfold

            if not self._api_key:
                raise ValueError(
                    "Blindfold API key is required. Pass api_key= or set "
                    "the BLINDFOLD_API_KEY environment variable."
                )
            self._client = Blindfold(
                api_key=self._api_key,
                region=self._region,
            )
        return self._client

    def _build_kwargs(self) -> Dict[str, Any]:
        """Build kwargs for Blindfold API calls."""
        kwargs: Dict[str, Any] = {"policy": self._policy}
        if self._entities is not None:
            kwargs["entities"] = self._entities
        if self._score_threshold is not None:
            kwargs["score_threshold"] = self._score_threshold
        return kwargs

    def _apply_method(self, client: Any, text: str, kwargs: Dict[str, Any]) -> Any:
        """Call the appropriate Blindfold SDK method."""
        method = self._pii_method
        sdk_method = getattr(client, method, None)
        if sdk_method is None:
            raise ValueError(f"Unknown pii_method: {method}")
        return sdk_method(text, **kwargs)

    def transform_documents(
        self, documents: Sequence[Document], **kwargs: Any
    ) -> Sequence[Document]:
        """Transform documents by protecting PII in page_content.

        For each document, detects and protects PII using the configured method.
        When ``pii_method="tokenize"``, the mapping is stored in metadata.
        """
        client = self._get_client()
        api_kwargs = self._build_kwargs()
        result_docs = []

        for doc in documents:
            result = self._apply_method(client, doc.page_content, api_kwargs)
            new_metadata = dict(doc.metadata)

            if self._pii_method == "tokenize" and hasattr(result, "mapping"):
                new_metadata["blindfold_mapping"] = result.mapping

            result_docs.append(
                Document(page_content=result.text, metadata=new_metadata)
            )

        return result_docs
