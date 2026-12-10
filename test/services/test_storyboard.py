from app.models.schema import VideoParams
from app.services.storyboard import compose_prompts, take_end

PLAN = {"motions": ["M0", "M1"], "shots": [
    {"take": 0, "event": "E0"}, {"take": 0, "event": "E1"}, {"take": 1, "event": "E2"}]}


def test_compose_tags_the_first_shot_of_each_take_as_a_cut():
    assert compose_prompts(PLAN) == [
        "[CUT] E0 M0 Ambient sound only, no music.",
        "[CONTINUE] E1 M0 Ambient sound only, no music.",
        "[CUT] E2 M1 Ambient sound only, no music."]


def test_take_end_stops_at_the_next_cut():
    assert take_end(PLAN, 0) == 2
    assert take_end(PLAN, 1) == 2
    assert take_end(PLAN, 2) == 3


def test_video_params_default_to_montage():
    params = VideoParams(video_subject="x")
    assert params.story_mode == "montage"
    assert params.story_plan is None


def _planner(monkeypatch, *responses):
    from app.services import llm

    sent = []
    replies = iter(responses)

    def generate(prompt, **_):
        sent.append(prompt)
        return next(replies)

    monkeypatch.setattr(llm, "_generate_response", generate)
    return llm, sent


def test_story_plan_prompt_states_the_continuous_rules(monkeypatch):
    llm, sent = _planner(monkeypatch, '{"takes": [{"motion": "M", "events": ["a", "b", "c"]}]}')
    llm.generate_story_plan("paper boat", "A boat goes down the gutter.", amount=3)
    prompt = sent[0]
    for phrase in ("never stops", "dolly", "looking back",
                   "cleared without the subject stopping", "the last shot", "3"):
        assert phrase in prompt, phrase
    assert "A boat goes down the gutter." in prompt


def test_story_plan_flattens_takes_into_shots(monkeypatch):
    llm, _ = _planner(monkeypatch, '{"takes": [{"motion": "M", "events": ["a", "b"]},'
                                   ' {"motion": "N", "events": ["c"]}]}')
    assert llm.generate_story_plan("s", "script", amount=3) == {
        "motions": ["M", "N"],
        "shots": [{"take": 0, "event": "a"}, {"take": 0, "event": "b"}, {"take": 1, "event": "c"}]}


def test_story_plan_trims_extra_shots_and_drops_blank_events(monkeypatch):
    llm, _ = _planner(monkeypatch, '{"takes": [{"motion": "M", "events": ["a", " ", "b", "c"]}]}')
    plan = llm.generate_story_plan("s", "script", amount=2)
    assert [shot["event"] for shot in plan["shots"]] == ["a", "b"]


def test_story_plan_drops_takes_without_a_motion_line(monkeypatch):
    llm, _ = _planner(monkeypatch, '{"takes": [{"motion": "", "events": ["a"]},'
                                   ' {"motion": "N", "events": ["b"]}]}')
    assert llm.generate_story_plan("s", "script", amount=2) == {
        "motions": ["N"], "shots": [{"take": 0, "event": "b"}]}


def test_story_plan_returns_empty_on_garbage(monkeypatch):
    from app.services import llm

    llm_mod, _ = _planner(monkeypatch, *["not json"] * llm._max_retries)
    assert llm_mod.generate_story_plan("s", "script", amount=2) == {}
