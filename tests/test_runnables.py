"""Tests for BlindfoldTokenizer and BlindfoldDetokenizer Runnables."""

import pytest
from unittest.mock import MagicMock, patch

from langchain_blindfold import BlindfoldTokenizer, BlindfoldDetokenizer, blindfold_protect
from tests.conftest import MockResponse


class TestBlindfoldTokenizerInit:
    """Test tokenizer initialization."""

    def test_default_params(self):
        t = BlindfoldTokenizer(api_key="test-key")
        assert t.policy == "basic"
        assert t.region is None
        assert t.entities is None
        assert t.score_threshold is None

    def test_custom_params(self):
        t = BlindfoldTokenizer(
            api_key="test-key",
            policy="gdpr_eu",
            region="eu",
            entities=["Person", "Email Address"],
            score_threshold=0.8,
        )
        assert t.policy == "gdpr_eu"
        assert t.region == "eu"
        assert t.entities == ["Person", "Email Address"]
        assert t.score_threshold == 0.8

    def test_api_key_from_env(self, monkeypatch):
        monkeypatch.setenv("BLINDFOLD_API_KEY", "env-key")
        t = BlindfoldTokenizer()
        # Key is resolved at client creation time, not init
        assert t.api_key is None  # Not set directly

    def test_missing_api_key_raises(self, monkeypatch):
        monkeypatch.delenv("BLINDFOLD_API_KEY", raising=False)
        t = BlindfoldTokenizer()
        with pytest.raises(ValueError, match="Blindfold API key is required"):
            t._get_client()


class TestBlindfoldTokenizerInvoke:
    """Test tokenizer invoke."""

    def test_tokenize_text(self, mock_blindfold_client):
        mock_blindfold_client.tokenize.return_value = MockResponse(
            text="Contact <Person_1> at <Email Address_1>",
            mapping={"<Person_1>": "John Doe", "<Email Address_1>": "john@example.com"},
        )

        t = BlindfoldTokenizer(api_key="test-key")
        t._client = mock_blindfold_client

        result = t.invoke("Contact John Doe at john@example.com")

        assert result == "Contact <Person_1> at <Email Address_1>"
        mock_blindfold_client.tokenize.assert_called_once()

    def test_mapping_stored(self, mock_blindfold_client):
        mock_blindfold_client.tokenize.return_value = MockResponse(
            text="<Person_1>",
            mapping={"<Person_1>": "John Doe"},
        )

        t = BlindfoldTokenizer(api_key="test-key")
        t._client = mock_blindfold_client
        t.invoke("John Doe")

        assert t.get_mapping() == {"<Person_1>": "John Doe"}

    def test_policy_passed_to_client(self, mock_blindfold_client):
        mock_blindfold_client.tokenize.return_value = MockResponse(text="safe")

        t = BlindfoldTokenizer(api_key="test-key", policy="gdpr_eu")
        t._client = mock_blindfold_client
        t.invoke("test")

        mock_blindfold_client.tokenize.assert_called_once_with("test", policy="gdpr_eu")

    def test_entities_and_threshold_passed(self, mock_blindfold_client):
        mock_blindfold_client.tokenize.return_value = MockResponse(text="safe")

        t = BlindfoldTokenizer(
            api_key="test-key",
            entities=["Person"],
            score_threshold=0.9,
        )
        t._client = mock_blindfold_client
        t.invoke("test")

        mock_blindfold_client.tokenize.assert_called_once_with(
            "test",
            policy="basic",
            entities=["Person"],
            score_threshold=0.9,
        )

    def test_mapping_accumulates(self, mock_blindfold_client):
        mock_blindfold_client.tokenize.side_effect = [
            MockResponse(text="<Person_1>", mapping={"<Person_1>": "John"}),
            MockResponse(text="<Person_2>", mapping={"<Person_2>": "Jane"}),
        ]

        t = BlindfoldTokenizer(api_key="test-key")
        t._client = mock_blindfold_client
        t.invoke("John")
        t.invoke("Jane")

        mapping = t.get_mapping()
        assert mapping == {"<Person_1>": "John", "<Person_2>": "Jane"}

    def test_clear_mapping(self, mock_blindfold_client):
        mock_blindfold_client.tokenize.return_value = MockResponse(
            text="<Person_1>",
            mapping={"<Person_1>": "John"},
        )

        t = BlindfoldTokenizer(api_key="test-key")
        t._client = mock_blindfold_client
        t.invoke("John")
        t.clear_mapping()

        assert t.get_mapping() == {}


class TestBlindfoldDetokenizer:
    """Test detokenizer."""

    def test_detokenize_text(self, mock_blindfold_client):
        mock_blindfold_client.tokenize.return_value = MockResponse(
            text="Hi <Person_1>",
            mapping={"<Person_1>": "John Doe"},
        )

        t = BlindfoldTokenizer(api_key="test-key")
        t._client = mock_blindfold_client
        d = BlindfoldDetokenizer(tokenizer=t)

        t.invoke("Hi John Doe")
        result = d.invoke("The response mentions <Person_1>")

        assert result == "The response mentions John Doe"

    def test_detokenize_clears_mapping(self, mock_blindfold_client):
        mock_blindfold_client.tokenize.return_value = MockResponse(
            text="<Person_1>",
            mapping={"<Person_1>": "John"},
        )

        t = BlindfoldTokenizer(api_key="test-key")
        t._client = mock_blindfold_client
        d = BlindfoldDetokenizer(tokenizer=t)

        t.invoke("John")
        d.invoke("<Person_1>")

        assert t.get_mapping() == {}

    def test_detokenize_no_mapping_returns_input(self):
        t = BlindfoldTokenizer(api_key="test-key")
        d = BlindfoldDetokenizer(tokenizer=t)

        result = d.invoke("no tokens here")
        assert result == "no tokens here"

    def test_detokenize_multiple_tokens(self, mock_blindfold_client):
        mock_blindfold_client.tokenize.return_value = MockResponse(
            text="<Person_1> at <Email Address_1>",
            mapping={
                "<Person_1>": "John Doe",
                "<Email Address_1>": "john@example.com",
            },
        )

        t = BlindfoldTokenizer(api_key="test-key")
        t._client = mock_blindfold_client
        d = BlindfoldDetokenizer(tokenizer=t)

        t.invoke("John Doe at john@example.com")
        result = d.invoke("Contact <Person_1> at <Email Address_1>")

        assert result == "Contact John Doe at john@example.com"


class TestBlindfoldProtect:
    """Test the blindfold_protect convenience function."""

    def test_returns_tuple(self):
        tokenize, detokenize = blindfold_protect(api_key="test-key")
        assert isinstance(tokenize, BlindfoldTokenizer)
        assert isinstance(detokenize, BlindfoldDetokenizer)

    def test_params_passed_to_tokenizer(self):
        tokenize, detokenize = blindfold_protect(
            api_key="test-key",
            policy="gdpr_eu",
            region="eu",
            entities=["Person"],
            score_threshold=0.8,
        )
        assert tokenize.policy == "gdpr_eu"
        assert tokenize.region == "eu"
        assert tokenize.entities == ["Person"]
        assert tokenize.score_threshold == 0.8

    def test_detokenizer_linked_to_tokenizer(self):
        tokenize, detokenize = blindfold_protect(api_key="test-key")
        assert detokenize.tokenizer is tokenize

    def test_chain_composition(self, mock_blindfold_client):
        mock_blindfold_client.tokenize.return_value = MockResponse(
            text="Hello <Person_1>",
            mapping={"<Person_1>": "John"},
        )

        tokenize, detokenize = blindfold_protect(api_key="test-key")
        tokenize._client = mock_blindfold_client

        # Simulate a chain: tokenize → identity → detokenize
        tokenized = tokenize.invoke("Hello John")
        assert tokenized == "Hello <Person_1>"

        restored = detokenize.invoke("Response to <Person_1>")
        assert restored == "Response to John"
