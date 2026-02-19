import pytest
from unittest.mock import MagicMock


class MockEntity:
    """Mock a DetectedEntity from the Blindfold SDK."""

    def __init__(self, type: str, text: str, start: int, end: int, score: float = 0.95):
        self.type = type
        self.text = text
        self.start = start
        self.end = end
        self.score = score


class MockResponse:
    """Mock a Blindfold API response."""

    def __init__(self, text: str = "", detected_entities=None, mapping=None):
        self.text = text
        self.detected_entities = detected_entities or []
        self.entities_count = len(self.detected_entities)
        self.mapping = mapping or {}


@pytest.fixture
def mock_blindfold_client():
    """Provide a mocked Blindfold client."""
    return MagicMock()


@pytest.fixture
def sample_entities():
    """Return sample detected entities for testing."""
    return [
        MockEntity(type="Person", text="John Doe", start=8, end=16, score=0.97),
        MockEntity(type="Email Address", text="john@example.com", start=20, end=36, score=0.99),
    ]
