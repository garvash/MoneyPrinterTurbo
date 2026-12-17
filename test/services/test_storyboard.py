from app.models.schema import VideoParams
from app.services.storyboard import CONTINUE_MOTION, FINALE, compose_prompts, take_end

PLAN = {"motions": ["M0", "M1"], "shots": [
    {"take": 0, "event": "E0"}, {"take": 0, "event": "E1"}, {"take": 1, "event": "E2"}]}


def test_compose_tags_the_first_shot_of_each_take_as_a_cut():
    assert compose_prompts(PLAN) == [
        "[CUT] E0 M0 Ambient sound only, no music.",
        "[CONTINUE] E1 M0 Ambient sound only, no music.",
        f"[CUT] E2 M1 {FINALE} Ambient sound only, no music."]


def test_only_middle_shots_get_the_short_motion_reminder():
    plan = {"motions": ["M0"], "shots": [{"take": 0, "event": f"E{i}"} for i in range(4)]}
    assert compose_prompts(plan)[:3] == [
        "[CUT] E0 M0 Ambient sound only, no music.",
        f"[CONTINUE] E1 {CONTINUE_MOTION} Ambient sound only, no music.",
        "[CONTINUE] E2 M0 Ambient sound only, no music."]


def test_a_continued_finale_swaps_the_motion_line_for_the_ending():
    plan = {"motions": ["M0"], "shots": [{"take": 0, "event": "E0"}, {"take": 0, "event": "E1"}]}
    assert compose_prompts(plan)[-1] == f"[CONTINUE] E1 {FINALE} Ambient sound only, no music."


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


# --- storyboard actions -------------------------------------------------------
import json as _json
import os
from unittest.mock import patch

import pytest

from app.services import storyboard
from app.services.storyboard import CONTINUE_MOTION
from app.utils import utils

ACTION_PLAN = {"motions": ["M0", "M1"], "shots": [
    {"take": 0, "event": "E0"}, {"take": 0, "event": "E1"}, {"take": 1, "event": "E2"}]}


@pytest.fixture
def task(tmp_path, monkeypatch):
    monkeypatch.setattr(utils, "task_dir", lambda sub="": str(tmp_path / sub) if sub else str(tmp_path))
    folder = tmp_path / "t1"
    folder.mkdir()
    for name in ("vid-0", "vid-1", "vid-2"):
        (folder / f"{name}.mp4").write_bytes(b"mp4")
        (folder / f"{name}.last.png").write_bytes(b"png")
    (folder / "audio.mp3").write_bytes(b"mp3")
    params = {"video_subject": "boat", "video_source": "comfyui", "story_mode": "continuous",
              "story_plan": ACTION_PLAN, "scene_prompts": compose_prompts(ACTION_PLAN)}
    (folder / "script.json").write_text(_json.dumps({
        "script": "narration", "search_terms": ["kw"], "params": params,
        "shot_clips": ["vid-0.mp4", "vid-1.mp4", "vid-2.mp4"]}), encoding="utf-8")
    return folder


def _saved(folder):
    return _json.loads((folder / "script.json").read_text(encoding="utf-8"))


@pytest.fixture
def comfy(task):
    """Stub ComfyUI: each job saves vid-new<N>.mp4 in the task folder."""
    made = []

    def save(url, directory, source):
        path = os.path.join(directory, f"vid-new{len(made)}.mp4")
        made.append(path)
        return path

    with patch.object(storyboard.comfyui, "generate_video", return_value="http://u") as gen, \
            patch.object(storyboard.comfyui, "uses_last_frame", return_value=True), \
            patch.object(storyboard.comfyui, "extract_last_frame", side_effect=lambda p: p[:-4] + ".last.png"), \
            patch("app.services.material._save_generated_video_with_retry", side_effect=save):
        yield gen


def test_load_returns_none_for_montage_and_old_tasks(task):
    assert storyboard.load("t1")["prompts"] == compose_prompts(ACTION_PLAN)
    payload = _saved(task)
    payload["params"]["story_mode"] = "montage"
    (task / "script.json").write_text(_json.dumps(payload), encoding="utf-8")
    assert storyboard.load("t1") is None
    del payload["shot_clips"]
    payload["params"]["story_mode"] = "continuous"
    (task / "script.json").write_text(_json.dumps(payload), encoding="utf-8")
    assert storyboard.load("t1") is None
    assert storyboard.load("no-such-task") is None


def test_redo_pins_both_ends(task, comfy):
    storyboard.redo_shot("t1", 1)
    prompt = comfy.call_args.args[0]
    assert prompt == "E1 M0 Ambient sound only, no music."
    assert comfy.call_args.kwargs["first_frame"] == str(task / "vid-0.last.png")
    assert comfy.call_args.kwargs["last_frame"] == str(task / "vid-1.last.png")
    assert _saved(task)["shot_clips"] == ["vid-0.mp4", "vid-new0.mp4", "vid-2.mp4"]


def test_redo_of_a_cut_pins_only_the_last_frame(task, comfy):
    storyboard.redo_shot("t1", 2)
    assert comfy.call_args.kwargs["first_frame"] == ""
    assert comfy.call_args.kwargs["last_frame"] == str(task / "vid-2.last.png")


def test_redo_of_a_shot_without_a_clip_is_refused(task, comfy):
    payload = _saved(task)
    payload["shot_clips"] = ["vid-0.mp4", ""]
    (task / "script.json").write_text(_json.dumps(payload), encoding="utf-8")
    for index in (1, 2):
        with pytest.raises(storyboard.StoryboardError):
            storyboard.redo_shot("t1", index)
    comfy.assert_not_called()


def test_redo_without_last_frame_support_is_refused(task, comfy):
    with patch.object(storyboard.comfyui, "uses_last_frame", return_value=False):
        with pytest.raises(storyboard.StoryboardError):
            storyboard.redo_shot("t1", 1)
    comfy.assert_not_called()


def test_redo_from_rerenders_to_the_end_of_the_take(task, comfy):
    storyboard.redo_from("t1", 0)
    calls = comfy.call_args_list
    assert len(calls) == 2
    assert calls[0].kwargs["first_frame"] == ""
    assert calls[1].kwargs["first_frame"] == str(task / "vid-new0.last.png")
    assert all(not call.kwargs.get("last_frame") for call in calls)
    assert _saved(task)["shot_clips"] == ["vid-new0.mp4", "vid-new1.mp4", "vid-2.mp4"]


def test_redo_names_the_shot_and_rewrites_the_job_file_with_the_edited_event(task, comfy):
    storyboard.set_event("t1", 1, "A bottle cap spins past.")
    with patch.object(storyboard.comfyui, "save_job_file") as save:
        storyboard.redo_shot("t1", 1)
    assert comfy.call_args.kwargs["save_as"] == "MoneyPrinterTurbo/t1/MoneyPrinterTurbo_02of03"
    assert comfy.call_args.kwargs["trial"] is False
    task_id, payload = save.call_args.args
    assert task_id == "t1"
    assert payload["params"]["video_script"] == "narration"
    assert payload["params"]["story_plan"]["shots"][1]["event"] == "A bottle cap spins past."


def test_redo_records_the_prompt_it_rendered_and_keeps_the_others(task, comfy):
    """A full rerun upscales a trial clip only if its recorded prompt matches, so a redo
    rendered with newer wording must record that wording."""
    payload = _saved(task)
    payload["params"]["scene_prompts"] = ["old 0", "old 1", "old 2"]
    (task / "script.json").write_text(_json.dumps(payload), encoding="utf-8")
    with patch.object(storyboard.comfyui, "save_job_file") as save:
        storyboard.redo_from("t1", 0)
    composed = compose_prompts(ACTION_PLAN)
    assert _saved(task)["params"]["scene_prompts"] == [composed[0], composed[1], "old 2"]
    assert save.call_args.args[1]["params"]["scene_prompts"] == [composed[0], composed[1], "old 2"]


def test_redo_from_renders_a_missing_shot(task, comfy):
    payload = _saved(task)
    payload["shot_clips"] = ["vid-0.mp4", ""]
    (task / "script.json").write_text(_json.dumps(payload), encoding="utf-8")
    storyboard.redo_from("t1", 1)
    assert comfy.call_args.kwargs["first_frame"] == str(task / "vid-0.last.png")
    assert _saved(task)["shot_clips"] == ["vid-0.mp4", "vid-new0.mp4"]


def test_set_event_recomposes_the_prompt_and_rejects_blank(task):
    storyboard.set_event("t1", 1, "  A bottle cap spins past.  ")
    params = _saved(task)["params"]
    assert params["story_plan"]["shots"][1]["event"] == "A bottle cap spins past."
    assert params["scene_prompts"][1] == (
        "[CONTINUE] A bottle cap spins past. M0 Ambient sound only, no music.")
    with pytest.raises(storyboard.StoryboardError):
        storyboard.set_event("t1", 1, "   ")
    with pytest.raises(ValueError):
        storyboard.set_event("t1", 1, "")


def _rebuild(task, bgm_type, bgm_file=""):
    from app.services import llm, task as task_service, voice

    payload = _saved(task)
    payload["params"].update(bgm_type=bgm_type, bgm_file=bgm_file)
    payload["shot_clips"] = ["vid-0.mp4", "", "vid-2.mp4"]
    (task / "script.json").write_text(_json.dumps(payload), encoding="utf-8")
    backend = task_service._render_backend
    with patch.object(backend, "combine_videos") as combine, \
            patch.object(backend, "generate_video", return_value=True) as render, \
            patch.object(voice, "get_audio_duration", return_value=12.0), \
            patch.object(task_service.sonilo, "generate_bgm") as paid, \
            patch.object(llm, "_generate_response") as ask, \
            patch.object(storyboard.comfyui, "generate_video") as comfy, \
            patch.object(task_service.sm.state, "update_task"):
        final = storyboard.rebuild("t1")
    paid.assert_not_called(); ask.assert_not_called(); comfy.assert_not_called()
    return final, combine.call_args.kwargs, render.call_args.kwargs


def test_rebuild_reuses_audio_and_never_calls_paid_music(task):
    (task / "sonilo-bgm-1.m4a").write_bytes(b"m4a")
    final, combine, render = _rebuild(task, "sonilo")
    assert final == str(task / "final-1.mp4")
    assert combine["video_paths"] == [str(task / "vid-0.mp4"), str(task / "vid-2.mp4")]
    assert combine["audio_file"] == str(task / "audio.mp3")
    assert combine["finish_last_clip"] is True
    assert render["bgm_file_override"] == str(task / "sonilo-bgm-1.m4a")
    assert render["subtitle_path"] == ""


def test_rebuild_drops_provider_music_it_cannot_reuse(task):
    _, _, render = _rebuild(task, "sonilo")
    assert render["bgm_file_override"] == ""


def test_rebuild_resolves_custom_and_pinned_music_as_before(task):
    _, _, render = _rebuild(task, "random", "/songs/output003.mp3")
    assert render["bgm_file_override"] is None
    assert render["params"].bgm_file == "/songs/output003.mp3"


def test_rebuild_without_narration_is_refused(task):
    (task / "audio.mp3").unlink()
    with pytest.raises(storyboard.StoryboardError):
        storyboard.rebuild("t1")


def test_has_storyboard_reads_a_loaded_script():
    params = {"video_source": "comfyui", "story_mode": "continuous", "story_plan": ACTION_PLAN}
    assert storyboard.has_storyboard({"params": params, "shot_clips": ["a.mp4"]})
    assert not storyboard.has_storyboard({"params": params})
    assert not storyboard.has_storyboard({"params": {**params, "draft": True}, "shot_clips": []})
    assert not storyboard.has_storyboard({"params": {**params, "story_mode": "montage"}, "shot_clips": []})
    assert not storyboard.has_storyboard(None)


def test_story_plan_retries_a_short_plan(monkeypatch):
    short = '{"takes": [{"motion": "M", "events": ["a"]}]}'
    full = '{"takes": [{"motion": "M", "events": ["a", "b"]}]}'
    llm, sent = _planner(monkeypatch, short, full)
    plan = llm.generate_story_plan("s", "script", amount=2)
    assert [shot["event"] for shot in plan["shots"]] == ["a", "b"]
    assert len(sent) == 2


def test_story_plan_accepts_a_short_plan_on_the_last_try(monkeypatch):
    from app.services import llm

    short = '{"takes": [{"motion": "M", "events": ["a"]}]}'
    llm_mod, sent = _planner(monkeypatch, *[short] * llm._max_retries)
    assert [shot["event"] for shot in llm_mod.generate_story_plan("s", "script", amount=2)["shots"]] == ["a"]
    assert len(sent) == llm._max_retries


def test_story_plan_ignores_events_that_are_not_a_list(monkeypatch):
    llm, _ = _planner(monkeypatch, '{"takes": [{"motion": "M", "events": "A leaf drifts"},'
                                   ' {"motion": "N", "events": ["b"]}]}')
    assert llm.generate_story_plan("s", "script", amount=1) == {
        "motions": ["N"], "shots": [{"take": 0, "event": "b"}]}


def test_is_valid_plan_rejects_malformed_plans():
    assert storyboard.is_valid_plan(ACTION_PLAN)
    assert not storyboard.is_valid_plan({"shots": [{"take": 0, "event": "a"}]})
    assert not storyboard.is_valid_plan({"motions": ["M"], "shots": [{"take": 1, "event": "a"}]})
    assert not storyboard.is_valid_plan({"motions": ["M"], "shots": [{"take": 0, "event": " "}]})
    assert not storyboard.is_valid_plan({"motions": ["M"], "shots": []})
    assert not storyboard.is_valid_plan({"motions": [""], "shots": [{"take": 0, "event": "a"}]})
    assert not storyboard.is_valid_plan(None)


def test_a_damaged_plan_has_no_storyboard(task):
    payload = _saved(task)
    payload["params"]["story_plan"] = {"motions": ["M"], "shots": [{"take": 3, "event": "a"}]}
    (task / "script.json").write_text(_json.dumps(payload), encoding="utf-8")
    assert storyboard.load("t1") is None


def test_adopt_clips_copies_cached_clips_into_the_task_folder(task, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "vid-a.mp4").write_bytes(b"A")
    (cache / "vid-a.last.png").write_bytes(b"P")
    payload = _saved(task)
    payload["shot_clips"] = [str(cache / "vid-a.mp4"), "", "vid-2.mp4"]
    (task / "script.json").write_text(_json.dumps(payload), encoding="utf-8")
    storyboard.adopt_clips("t1")
    assert _saved(task)["shot_clips"] == ["vid-a.mp4", "", "vid-2.mp4"]
    assert (task / "vid-a.mp4").read_bytes() == b"A"
    assert (task / "vid-a.last.png").read_bytes() == b"P"
    assert storyboard.load("t1")["clips"][0] == str(task / "vid-a.mp4")


def test_adopt_clips_drops_clips_that_no_longer_exist(task, tmp_path):
    payload = _saved(task)
    payload["shot_clips"] = [str(tmp_path / "gone" / "vid-x.mp4")]
    (task / "script.json").write_text(_json.dumps(payload), encoding="utf-8")
    storyboard.adopt_clips("t1")
    assert _saved(task)["shot_clips"] == [""]
