"""Tests for BlindfoldPIITransformer."""

import pytest
from unittest.mock import MagicMock

from langchain_core.documents import Document

from langchain_blindfold import BlindfoldPIITransformer
from tests.conftest import MockResponse


class TestBlindfoldPIITransformerInit:
    """Test transformer initialization."""

    def test_default_params(self):
        t = BlindfoldPIITransformer(api_key="test-key")
        assert t._policy == "basic"
        assert t._pii_method == "tokenize"
        assert t._region is None
        assert t._entities is None
        assert t._score_threshold is None

    def test_custom_params(self):
        t = BlindfoldPIITransformer(
            api_key="test-key",
            policy="hipaa_us",
            pii_method="redact",
            region="us",
            entities=["Person", "SSN"],
            score_threshold=0.9,
        )
        assert t._policy == "hipaa_us"
        assert t._pii_method == "redact"
        assert t._region == "us"
        assert t._entities == ["Person", "SSN"]
        assert t._score_threshold == 0.9

    def test_invalid_pii_method(self):
        with pytest.raises(ValueError, match="pii_method must be one of"):
            BlindfoldPIITransformer(api_key="test-key", pii_method="invalid")

    def test_api_key_from_env(self, monkeypatch):
        monkeypatch.setenv("BLINDFOLD_API_KEY", "env-key")
        t = BlindfoldPIITransformer()
        assert t._api_key == "env-key"

    def test_missing_api_key_raises(self, monkeypatch):
        monkeypatch.delenv("BLINDFOLD_API_KEY", raising=False)
        t = BlindfoldPIITransformer()
        with pytest.raises(ValueError, match="Blindfold API key is required"):
            t._get_client()


class TestTransformDocuments:
    """Test document transformation."""

    def test_tokenize_documents(self):
        mock_client = MagicMock()
        mock_client.tokenize.return_value = MockResponse(
            text="Contact <Person_1> at <Email Address_1>",
            mapping={"<Person_1>": "John Doe", "<Email Address_1>": "john@example.com"},
        )

        t = BlindfoldPIITransformer(api_key="test-key")
        t._client = mock_client

        docs = [Document(page_content="Contact John Doe at john@example.com")]
        result = t.transform_documents(docs)

        assert len(result) == 1
        assert result[0].page_content == "Contact <Person_1> at <Email Address_1>"
        assert result[0].metadata["blindfold_mapping"] == {
            "<Person_1>": "John Doe",
            "<Email Address_1>": "john@example.com",
        }

    def test_redact_documents(self):
        mock_client = MagicMock()
        mock_client.redact.return_value = MockResponse(
            text="Contact [REDACTED] at [REDACTED]",
        )

        t = BlindfoldPIITransformer(api_key="test-key", pii_method="redact")
        t._client = mock_client

        docs = [Document(page_content="Contact John Doe at john@example.com")]
        result = t.transform_documents(docs)

        assert result[0].page_content == "Contact [REDACTED] at [REDACTED]"
        assert "blindfold_mapping" not in result[0].metadata

    def test_mask_documents(self):
        mock_client = MagicMock()
        mock_client.mask.return_value = MockResponse(text="Contact J****oe at j****om")

        t = BlindfoldPIITransformer(api_key="test-key", pii_method="mask")
        t._client = mock_client

        docs = [Document(page_content="Contact John Doe at john@example.com")]
        result = t.transform_documents(docs)

        assert result[0].page_content == "Contact J****oe at j****om"

    def test_hash_documents(self):
        mock_client = MagicMock()
        mock_client.hash.return_value = MockResponse(text="Contact HASH_abc at HASH_def")

        t = BlindfoldPIITransformer(api_key="test-key", pii_method="hash")
        t._client = mock_client

        docs = [Document(page_content="Contact John Doe at john@example.com")]
        result = t.transform_documents(docs)

        assert result[0].page_content == "Contact HASH_abc at HASH_def"

    def test_synthesize_documents(self):
        mock_client = MagicMock()
        mock_client.synthesize.return_value = MockResponse(
            text="Contact Jane Smith at jane@example.org"
        )

        t = BlindfoldPIITransformer(api_key="test-key", pii_method="synthesize")
        t._client = mock_client

        docs = [Document(page_content="Contact John Doe at john@example.com")]
        result = t.transform_documents(docs)

        assert result[0].page_content == "Contact Jane Smith at jane@example.org"

    def test_encrypt_documents(self):
        mock_client = MagicMock()
        mock_client.encrypt.return_value = MockResponse(text="Contact ENC_abc at ENC_def")

        t = BlindfoldPIITransformer(api_key="test-key", pii_method="encrypt")
        t._client = mock_client

        docs = [Document(page_content="Contact John Doe at john@example.com")]
        result = t.transform_documents(docs)

        assert result[0].page_content == "Contact ENC_abc at ENC_def"

    def test_multiple_documents(self):
        mock_client = MagicMock()
        mock_client.tokenize.side_effect = [
            MockResponse(text="<Person_1>", mapping={"<Person_1>": "Alice"}),
            MockResponse(text="<Person_1>", mapping={"<Person_1>": "Bob"}),
        ]

        t = BlindfoldPIITransformer(api_key="test-key")
        t._client = mock_client

        docs = [
            Document(page_content="Alice"),
            Document(page_content="Bob"),
        ]
        result = t.transform_documents(docs)

        assert len(result) == 2
        assert result[0].page_content == "<Person_1>"
        assert result[1].page_content == "<Person_1>"

    def test_preserves_existing_metadata(self):
        mock_client = MagicMock()
        mock_client.tokenize.return_value = MockResponse(
            text="<Person_1>",
            mapping={"<Person_1>": "John"},
        )

        t = BlindfoldPIITransformer(api_key="test-key")
        t._client = mock_client

        docs = [Document(page_content="John", metadata={"source": "test.txt"})]
        result = t.transform_documents(docs)

        assert result[0].metadata["source"] == "test.txt"
        assert result[0].metadata["blindfold_mapping"] == {"<Person_1>": "John"}

    def test_policy_passed_to_client(self):
        mock_client = MagicMock()
        mock_client.tokenize.return_value = MockResponse(text="safe")

        t = BlindfoldPIITransformer(api_key="test-key", policy="gdpr_eu")
        t._client = mock_client

        t.transform_documents([Document(page_content="test")])

        mock_client.tokenize.assert_called_once_with("test", policy="gdpr_eu")

    def test_entities_and_threshold_passed(self):
        mock_client = MagicMock()
        mock_client.tokenize.return_value = MockResponse(text="safe")

        t = BlindfoldPIITransformer(
            api_key="test-key",
            entities=["Person"],
            score_threshold=0.9,
        )
        t._client = mock_client

        t.transform_documents([Document(page_content="test")])

        mock_client.tokenize.assert_called_once_with(
            "test",
            policy="basic",
            entities=["Person"],
            score_threshold=0.9,
        )

    def test_empty_documents(self):
        mock_client = MagicMock()

        t = BlindfoldPIITransformer(api_key="test-key")
        t._client = mock_client

        result = t.transform_documents([])
        assert result == []
