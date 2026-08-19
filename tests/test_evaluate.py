from eval.evaluate import score_case


def test_score_case_passes_on_match_no_escalation():
    case = {"question": "q", "must_include_any": ["hello"], "must_not_escalate": True}
    result = score_case(case, answer="Well, hello there!", escalated=False)
    assert result.passed
    assert result.matched_phrase == "hello"


def test_score_case_fails_on_missing_phrase():
    case = {"question": "q", "must_include_any": ["hello"], "must_not_escalate": True}
    result = score_case(case, answer="unrelated answer", escalated=False)
    assert not result.passed
    assert result.matched_phrase is None


def test_score_case_fails_on_unexpected_escalation():
    case = {"question": "q", "must_include_any": ["hello"], "must_not_escalate": True}
    result = score_case(case, answer="hello there", escalated=True)
    assert not result.passed


def test_score_case_expects_escalation_for_unanswerable():
    case = {"question": "q", "must_include_any": [], "must_not_escalate": False}
    result = score_case(case, answer="I don't know, escalating.", escalated=True)
    assert result.passed
