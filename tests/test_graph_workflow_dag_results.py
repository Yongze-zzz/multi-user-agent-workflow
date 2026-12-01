"""Regression tests for workflow result ownership."""

from aag.models.graph_workflow_dag import GraphWorkflowDAG, WorkflowStep


def test_add_algorithm_result_does_not_mutate_scheduler_result():
    step = WorkflowStep(step_id=1, question="Return the top two scores")
    raw_scores = {"a": 0.7, "b": 0.3}
    tool_result_data = {
        "original_result": raw_scores,
        "top_2_nodes": raw_scores,
    }
    output_schema = {
        "description": "Top two nodes",
        "type": "dict",
        "fields": {
            "original_result": {
                "type": "dict",
                "field_description": "All scores",
            },
            "top_2_nodes": {
                "type": "dict",
                "field_description": "Top two scores",
            },
        },
    }

    step.add_algorithm_result(
        tool_name="run_pagerank",
        tool_result_data=tool_result_data,
        output_schema=output_schema,
        is_has_extract_code=True,
    )

    assert tool_result_data["original_result"] == raw_scores
    assert step.result[1].value == {"original_result": raw_scores}
    assert step.result[2].value == {"top_2_nodes": raw_scores}


def test_add_algorithm_result_preserves_unwrapped_raw_mapping():
    step = WorkflowStep(step_id=1, question="Compute all centrality scores")
    raw_scores = {"a": 0.7, "b": 0.3}
    output_schema = {
        "description": "Raw centrality scores",
        "type": "dict",
        "fields": {
            "original_result": {
                "type": "dict",
                "field_description": "All scores",
            }
        },
    }

    step.add_algorithm_result(
        tool_name="run_betweenness_centrality",
        tool_result_data=raw_scores,
        output_schema=output_schema,
        is_has_extract_code=False,
    )

    assert step.result[1].value == {"original_result": raw_scores}


def test_refresh_dependency_trusts_explicit_aggregation_edges_without_llm():
    dag = GraphWorkflowDAG()
    first = dag.add_step("Run pagerank.", "pagerank")
    second = dag.add_step("Run betweenness centrality.", "betweenness_centrality")
    report = dag.add_step("Report both rankings and their intersection.")
    dag.add_dependency(first, report)
    dag.add_dependency(second, report)

    class ReasonerThatMustNotRun:
        def check_data_dependency(self, **_kwargs):
            raise AssertionError("explicit aggregation dependencies need no LLM call")

    dag.refresh_data_dependency(ReasonerThatMustNotRun())

    assert dag.get_data_dependency(report) == {first, second}


if __name__ == "__main__":
    test_add_algorithm_result_does_not_mutate_scheduler_result()
