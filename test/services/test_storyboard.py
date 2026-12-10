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
