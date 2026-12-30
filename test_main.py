from types import SimpleNamespace
import pytest
import main


class FakeChain:
    def __init__(self, content):
        self.content = content

    def __or__(self, _other):
        return self

    def invoke(self, _inputs):
        return SimpleNamespace(content=self.content)


@pytest.fixture
def fake_llm(monkeypatch):
    def _set_response(content):
        monkeypatch.setattr(main.ChatPromptTemplate, "from_template", lambda _t: FakeChain(content))
    return _set_response


def test_should_continue_ends_when_post_is_good():
    state = {"is_good": True, "iterations": 1}
    assert main.should_continue(state) == "end"


def test_should_continue_rewrites_when_post_is_bad_and_attempts_left():
    state = {"is_good": False, "iterations": 1}
    assert main.should_continue(state) == "rewrite"


def test_should_continue_ends_when_max_iterations_reached():
    state = {"is_good": False, "iterations": 3}
    assert main.should_continue(state) == "end"


def test_writer_node_returns_draft_and_increments_iterations(fake_llm):
    fake_llm("Sample LinkedIn post 🚀")
    state = {"topic": "AI", "draft": "", "feedback": "", "is_good": False, "iterations": 0}

    result = main.writer_node(state)

    assert result == {"draft": "Sample LinkedIn post 🚀", "iterations": 1}


def test_critic_node_accepts_post_starting_with_yes(fake_llm):
    fake_llm("YES, the post is short and has emojis.")
    state = {"topic": "AI", "draft": "Post 🚀", "feedback": "", "is_good": False, "iterations": 1}

    result = main.critic_node(state)

    assert result["is_good"] is True
    assert result["feedback"] == "YES, the post is short and has emojis."


def test_critic_node_accepts_lowercase_and_leading_whitespace(fake_llm):
    fake_llm("  yes it is fine")
    state = {"topic": "AI", "draft": "Post 🚀", "feedback": "", "is_good": False, "iterations": 1}

    assert main.critic_node(state)["is_good"] is True


def test_critic_node_rejects_post_starting_with_no(fake_llm):
    fake_llm("NO, the post is too long and has no emojis.")
    state = {"topic": "AI", "draft": "Post", "feedback": "", "is_good": False, "iterations": 1}

    result = main.critic_node(state)

    assert result["is_good"] is False
    assert result["feedback"] == "NO, the post is too long and has no emojis."


def test_critic_node_rejects_response_that_mentions_yes_later(fake_llm):
    fake_llm("NO, although it could be YES with changes.")
    state = {"topic": "AI", "draft": "Post", "feedback": "", "is_good": False, "iterations": 1}

    assert main.critic_node(state)["is_good"] is False
