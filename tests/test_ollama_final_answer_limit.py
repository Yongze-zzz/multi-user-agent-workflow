from types import SimpleNamespace

from aag.reasoner.model_deployment import OllamaEnv


class _FakeBoundedLLM:
    def __init__(self, additional_kwargs, calls):
        self.additional_kwargs = additional_kwargs
        self._calls = calls

    def complete(self, prompt):
        self._calls.append(
            {"prompt": prompt, "additional_kwargs": dict(self.additional_kwargs)}
        )
        return SimpleNamespace(text="bounded final report")

    def chat(self, messages):
        self._calls.append(
            {"messages": messages, "additional_kwargs": dict(self.additional_kwargs)}
        )
        return SimpleNamespace(
            message=SimpleNamespace(content="bounded history response")
        )


class _FakePlannerLLM:
    def __init__(self):
        self.additional_kwargs = {"seed": 42}
        self.copy_updates = []
        self.calls = []

    def model_copy(self, *, update):
        self.copy_updates.append(update)
        return _FakeBoundedLLM(update["additional_kwargs"], self.calls)


def test_final_answer_uses_bounded_copy_without_mutating_planner_llm():
    env = object.__new__(OllamaEnv)
    env.llm = _FakePlannerLLM()
    env.final_answer_num_predict = 384

    answer = env.generate_answer_from_algorithm_result(
        question="Report the result",
        tool_description="deterministic aggregation",
        tool_result={"intersection": ["a"]},
    )

    assert answer == "bounded final report"
    assert env.llm.additional_kwargs == {"seed": 42}
    assert env.llm.copy_updates == [
        {"additional_kwargs": {"seed": 42, "num_predict": 384}}
    ]
    assert env.llm.calls[0]["additional_kwargs"]["num_predict"] == 384


def test_planner_and_history_use_independent_bounded_copies():
    env = object.__new__(OllamaEnv)
    env.llm = _FakePlannerLLM()
    env.planner_num_predict = 768
    env.history_num_predict = 512

    assert env.execute_prompt("planner", parse_json=False) == "bounded final report"
    assert env.chat([{"role": "user", "content": "history"}]) == (
        "bounded history response"
    )

    assert env.llm.additional_kwargs == {"seed": 42}
    assert [
        update["additional_kwargs"]["num_predict"]
        for update in env.llm.copy_updates
    ] == [768, 512]


def test_thinking_only_model_does_not_receive_unsupported_no_think_switch():
    env = object.__new__(OllamaEnv)
    env.llm = _FakePlannerLLM()
    env.planner_num_predict = 7000
    env.history_num_predict = 4096
    env.thinking = False
    messages = [{"role": "user", "content": "reuse the prior result"}]

    env.execute_prompt("build a compact DAG", parse_json=False)
    env.chat(messages)

    assert env.llm.calls[0]["prompt"] == "build a compact DAG"
    assert env.llm.calls[1]["messages"][-1].content == "reuse the prior result"
    assert messages == [{"role": "user", "content": "reuse the prior result"}]
