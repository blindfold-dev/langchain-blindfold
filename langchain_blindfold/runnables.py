"""LangChain Runnables for Blindfold PII tokenization and detokenization.

Provides BlindfoldTokenizer and BlindfoldDetokenizer that can be composed
into LangChain chains with the pipe operator:

    tokenize, detokenize = blindfold_protect(policy="basic")
    chain = tokenize | prompt | llm | (lambda msg: msg.content) | detokenize
"""

import os
import threading
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.runnables import RunnableConfig, RunnableSerializable

VALID_PII_METHODS = ("tokenize", "redact", "mask", "hash", "synthesize", "encrypt")


class BlindfoldTokenizer(RunnableSerializable[str, str]):
    """Tokenizes PII in text using the Blindfold API.

    Replaces PII with tokens (e.g., ``<Person_1>``) and stores the mapping
    so a paired BlindfoldDetokenizer can restore originals later.

    Parameters
    ----------
    api_key : str, optional
        Blindfold API key. Falls back to ``BLINDFOLD_API_KEY`` env var.
    region : str, optional
        ``"eu"`` or ``"us"`` for data residency.
    policy : str
        Detection policy (``basic``, ``gdpr_eu``, ``hipaa_us``, ``pci_dss``, ``strict``).
    entities : list[str], optional
        Specific entity types to detect.
    score_threshold : float, optional
        Confidence threshold (0.0-1.0).
    """

    api_key: Optional[str] = None
    region: Optional[str] = None
    policy: str = "basic"
    entities: Optional[List[str]] = None
    score_threshold: Optional[float] = None

    model_config = {"arbitrary_types_allowed": True}

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        object.__setattr__(self, "_client", None)
        object.__setattr__(self, "_lock", threading.Lock())
        object.__setattr__(self, "_mapping", {})

    def _get_client(self) -> Any:
        """Lazy-initialize the Blindfold client."""
        if self._client is None:
            from blindfold import Blindfold

            key = self.api_key or os.environ.get("BLINDFOLD_API_KEY")
            if not key:
                raise ValueError(
                    "Blindfold API key is required. Pass api_key= or set "
                    "the BLINDFOLD_API_KEY environment variable."
                )
            object.__setattr__(
                self, "_client", Blindfold(api_key=key, region=self.region)
            )
        return self._client

    def _build_kwargs(self) -> Dict[str, Any]:
        """Build kwargs for Blindfold API calls."""
        kwargs: Dict[str, Any] = {"policy": self.policy}
        if self.entities is not None:
            kwargs["entities"] = self.entities
        if self.score_threshold is not None:
            kwargs["score_threshold"] = self.score_threshold
        return kwargs

    def get_mapping(self) -> Dict[str, str]:
        """Return the current token-to-original mapping."""
        with self._lock:
            return dict(self._mapping)

    def clear_mapping(self) -> None:
        """Clear the stored mapping."""
        with self._lock:
            self._mapping.clear()

    def invoke(
        self, input: str, config: Optional[RunnableConfig] = None, **kwargs: Any
    ) -> str:
        """Tokenize PII in the input text.

        Calls the Blindfold API to detect and replace PII with tokens.
        Stores the mapping for later detokenization.
        """
        client = self._get_client()
        result = client.tokenize(str(input), **self._build_kwargs())
        with self._lock:
            self._mapping.update(result.mapping)
        return result.text


class BlindfoldDetokenizer(RunnableSerializable[str, str]):
    """Restores original PII values from tokenized text.

    Uses the mapping stored by a paired BlindfoldTokenizer to replace
    tokens back with original values. This is a client-side operation
    that does not call the Blindfold API.

    Parameters
    ----------
    tokenizer : BlindfoldTokenizer
        The tokenizer whose mapping to use for detokenization.
    """

    tokenizer: BlindfoldTokenizer

    model_config = {"arbitrary_types_allowed": True}

    def invoke(
        self, input: str, config: Optional[RunnableConfig] = None, **kwargs: Any
    ) -> str:
        """Detokenize the input text using the stored mapping.

        Replaces tokens (e.g., ``<Person_1>``) with their original values.
        Clears the mapping after use.
        """
        mapping = self.tokenizer.get_mapping()
        if not mapping:
            return str(input)

        text = str(input)
        for token, original in mapping.items():
            text = text.replace(token, original)

        self.tokenizer.clear_mapping()
        return text


def blindfold_protect(
    api_key: Optional[str] = None,
    region: Optional[str] = None,
    policy: str = "basic",
    entities: Optional[List[str]] = None,
    score_threshold: Optional[float] = None,
) -> Tuple[BlindfoldTokenizer, BlindfoldDetokenizer]:
    """Create a paired tokenizer and detokenizer for use in LangChain chains.

    Returns
    -------
    tuple[BlindfoldTokenizer, BlindfoldDetokenizer]
        A (tokenize, detokenize) pair that can be composed into a chain::

            tokenize, detokenize = blindfold_protect(policy="gdpr_eu", region="eu")
            chain = tokenize | prompt | llm | (lambda msg: msg.content) | detokenize
    """
    tokenizer = BlindfoldTokenizer(
        api_key=api_key,
        region=region,
        policy=policy,
        entities=entities,
        score_threshold=score_threshold,
    )
    detokenizer = BlindfoldDetokenizer(tokenizer=tokenizer)
    return tokenizer, detokenizer
