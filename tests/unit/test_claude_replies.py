"""
Claude Sonnet 5.5: no temperature sent, list-shaped replies, refusals.
"""

from unittest.mock import Mock, patch

import pytest

from src.common.exceptions import LLMProviderError
from src.common.utils import reply_text
from src.prompt_routing.classifier import IntentClassifier
from src.prompt_routing.handlers.direct_response import DirectResponseHandler


def test_reply_text_reads_a_string_reply():
    assert reply_text(Mock(content="plain", response_metadata={})) == "plain"


def test_reply_text_reads_text_after_a_thinking_block():
    """Sonnet 5.5 thinks by default; ChatAnthropic then returns a list of blocks."""
    message = Mock(
        content=[
            {"type": "thinking", "thinking": ""},
            {"type": "text", "text": '{"intent": "direct_response"}'},
        ],
        response_metadata={"stop_reason": "end_turn"},
    )
    assert reply_text(message) == '{"intent": "direct_response"}'


def test_reply_text_raises_on_refusal():
    message = Mock(content=[], response_metadata={"stop_reason": "refusal"})
    with pytest.raises(LLMProviderError, match="refusal"):
        reply_text(message)


@pytest.mark.parametrize("build", [IntentClassifier, DirectResponseHandler])
def test_default_llm_gets_no_temperature(build):
    """Sonnet 5.5 refuses a non-default temperature, so none is passed."""
    with patch("langchain_anthropic.ChatAnthropic") as chat_anthropic:
        build()
    kwargs = chat_anthropic.call_args.kwargs
    assert kwargs["model"] == "claude-sonnet-5-5"
    assert "temperature" not in kwargs
