import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import requests

from app.config import config
from app.services import comfyui, material

WORKFLOW = {
    "1": {"class_type": "CLIPTextEncode", "inputs": {"text": 'cinematic, {{prompt}}'}},
    "2": {"class_type": "SaveVideo", "inputs": {"filename_prefix": "video/mpt"}},
}
HISTORY_OUTPUTS = {
    "2": {
        "images": [{"filename": "mpt_00001_.mp4", "subfolder": "video", "type": "output"}],
        "animated": [True],
    }
}


@pytest.fixture(autouse=True)
def workflow_file(tmp_path):
    original_app = dict(config.app)
    path = tmp_path / "workflow_api.json"
    path.write_text(json.dumps(WORKFLOW), encoding="utf-8")
    config.app.update({
        "comfyui_base_url": "http://comfy.test:8188/",
        "comfyui_workflow_path": str(path),
        "comfyui_timeout": 30,
    })
    with patch.object(comfyui, "POLL_INTERVAL_SECONDS", 0):
        yield path
    config.app.clear()
    config.app.update(original_app)


def _response(payload, status_code=200):
    return SimpleNamespace(status_code=status_code, json=lambda: payload, text=json.dumps(payload))


def test_prompt_with_quotes_is_substituted_without_breaking_json():
    workflow = comfyui.load_workflow('a "red" car')
    assert workflow["1"]["inputs"]["text"] == 'cinematic, a "red" car'


def test_ui_format_workflow_is_rejected(workflow_file):
    workflow_file.write_text(json.dumps({"nodes": [], "links": []}), encoding="utf-8")
    with pytest.raises(comfyui.ComfyUIError, match="Export \\(API\\)"):
        comfyui.load_workflow("x")


def test_missing_placeholder_is_rejected(workflow_file):
    workflow_file.write_text(json.dumps({"1": {"class_type": "X", "inputs": {}}}), encoding="utf-8")
    with pytest.raises(comfyui.ComfyUIError, match="placeholder"):
        comfyui.load_workflow("x")


def test_generate_video_returns_view_url_for_the_video_output():
    history = [
        _response({}),
        _response({"p1": {"status": {"status_str": "success", "completed": True}, "outputs": HISTORY_OUTPUTS}}),
    ]
    with patch.object(comfyui.requests, "post", return_value=_response({"prompt_id": "p1"})) as post, \
            patch.object(comfyui.requests, "get", side_effect=history):
        url = comfyui.generate_video("sunset")
    assert post.call_args.args[0] == "http://comfy.test:8188/prompt"
    assert post.call_args.kwargs["json"]["prompt"]["1"]["inputs"]["text"] == "cinematic, sunset"
    assert url == (
        "http://comfy.test:8188/view?filename=mpt_00001_.mp4&subfolder=video"
        "&type=output&prompt_id=p1"
    )


def test_failed_job_returns_empty_so_the_next_scene_can_run():
    failed = _response({"p1": {"status": {"status_str": "error", "completed": False}, "outputs": {}}})
    with patch.object(comfyui.requests, "post", return_value=_response({"prompt_id": "p1"})), \
            patch.object(comfyui.requests, "get", return_value=failed):
        assert comfyui.generate_video("sunset") == ""


def test_unreachable_server_raises():
    with patch.object(comfyui.requests, "post", side_effect=requests.ConnectionError("refused")):
        with pytest.raises(comfyui.ComfyUIError, match="cannot reach"):
            comfyui.generate_video("sunset")


def test_rejected_workflow_raises():
    with patch.object(comfyui.requests, "post", return_value=_response({"error": "bad node"}, 400)):
        with pytest.raises(comfyui.ComfyUIError, match="HTTP 400"):
            comfyui.generate_video("sunset")


def test_material_loop_stops_once_voiceover_is_covered(tmp_path):
    urls = iter(["http://u/1", "", "http://u/3", "http://u/4"])
    with patch.object(material.comfyui, "generate_video", side_effect=lambda term, **_: next(urls)) as gen, \
            patch.object(material, "_save_generated_video_with_retry", side_effect=lambda url, *_: f"{tmp_path}/{url[-1]}.mp4"), \
            patch.object(material, "_get_downloaded_video_duration", return_value=6.0), \
            patch.object(material, "_persist_material_sources") as persist:
        paths = material.download_videos(
            task_id="t1",
            search_terms=["a", "b", "c", "d", "e"],
            source="comfyui",
            audio_duration=9.0,
            max_clip_duration=5,
        )
    # "b" failed and was skipped; 5s + 5s covers 9s, so "d" and "e" never run.
    assert paths == [f"{tmp_path}/1.mp4", f"{tmp_path}/3.mp4"]
    assert gen.call_count == 3
    assert len(persist.call_args.args[1]) == 2


def test_task_sends_script_scene_prompts_not_keywords_to_comfyui():
    from app.models.schema import VideoParams
    from app.services import llm, state as sm
    from app.services import task as task_service

    params = VideoParams(
        video_subject="fire safety", video_source="comfyui", video_clip_duration=5
    )
    scenes = ["A woman wakes to a smoke alarm.", "The same woman touches the door."]
    with (
        patch.object(llm, "generate_terms", return_value=scenes) as generate_terms,
        patch.object(task_service.material, "download_videos", return_value=["a.mp4"]) as download,
        patch.object(task_service, "save_script_data"),
        patch.object(sm.state, "update_task"),
    ):
        result = task_service.get_video_materials(
            "t", params, ["fire alarm"], audio_duration=11, video_script="Smoke rises..."
        )

    assert result == ["a.mp4"]
    assert generate_terms.call_args.kwargs["scene_prompts"] is True
    assert generate_terms.call_args.kwargs["video_script"] == "Smoke rises..."
    assert generate_terms.call_args.kwargs["amount"] == 3  # ceil(11s / 5s)
    assert download.call_args.kwargs["search_terms"] == scenes


def test_task_falls_back_to_keywords_when_scene_prompts_fail():
    from app.models.schema import VideoParams
    from app.services import llm, state as sm
    from app.services import task as task_service

    params = VideoParams(video_subject="fire safety", video_source="comfyui")
    with (
        patch.object(llm, "generate_terms", return_value=[]),
        patch.object(task_service.material, "download_videos", return_value=["a.mp4"]) as download,
        patch.object(sm.state, "update_task"),
    ):
        task_service.get_video_materials(
            "t", params, ["fire alarm"], audio_duration=5, video_script="Smoke rises..."
        )

    assert download.call_args.kwargs["search_terms"] == ["fire alarm"]


def test_comfyui_error_fails_the_task_cleanly():
    from app.models.schema import VideoParams
    from app.services import state as sm
    from app.services import task as task_service

    params = VideoParams(video_subject="fire safety", video_source="comfyui")
    with (
        patch.object(
            task_service.material, "download_videos",
            side_effect=comfyui.ComfyUIError("cannot reach ComfyUI"),
        ),
        patch.object(sm.state, "update_task") as update_task,
    ):
        result = task_service.get_video_materials("t", params, ["fire alarm"], audio_duration=5)

    assert result is None
    assert "cannot reach ComfyUI" in str(update_task.call_args)


def test_scene_prompt_mode_asks_for_described_shots_in_script_order(monkeypatch):
    from app.services import llm

    sent = {}

    def generate(prompt, **_):
        sent["prompt"] = prompt
        return '["A woman wakes to a smoke alarm, slow push-in.", "She touches the door."]'

    monkeypatch.setattr(llm, "_generate_response", generate)
    prompts = llm.generate_terms(
        "fire safety", "Search terms stay untouched here.", amount=2, scene_prompts=True
    )

    assert prompts == ["A woman wakes to a smoke alarm, slow push-in.", "She touches the door."]
    assert "Scene Prompt Writer" in sent["prompt"]
    assert "same order as the script narration" in sent["prompt"]
    assert "[CONTINUE]" in sent["prompt"] and "[CUT]" in sent["prompt"]
    # A [CONTINUE] that reframes, or names a direction, makes the video model
    # move the subject against the direction its first frame already set.
    assert "same camera angle and framing" in sent["prompt"]
    assert "does not name a new direction of travel" in sent["prompt"]
    assert "left to right" not in sent["prompt"]
    assert "as few [CUT]s as the narration allows" in sent["prompt"]
    assert "1-3 words" not in sent["prompt"]
    assert "Search terms stay untouched here." in sent["prompt"]


CHAINED_WORKFLOW = {
    "1": {"class_type": "MiniMaxH3ImageToVideo",
          "inputs": {"prompt": "{{prompt}}", "first_frame": ["9", 0], "width": ["7", 0]}},
    "7": {"class_type": "ResolutionSelector", "inputs": {}},
    "9": {"class_type": "LoadImage", "inputs": {"image": "{{first_frame}}"}},
}


def test_first_clip_drops_the_first_frame_node_and_its_link(workflow_file):
    workflow_file.write_text(json.dumps(CHAINED_WORKFLOW), encoding="utf-8")
    workflow = comfyui.load_workflow("smoke")
    assert "9" not in workflow
    assert workflow["1"]["inputs"] == {"prompt": "smoke", "width": ["7", 0]}


def test_later_clips_load_the_uploaded_first_frame(workflow_file, tmp_path):
    workflow_file.write_text(json.dumps(CHAINED_WORKFLOW), encoding="utf-8")
    frame = tmp_path / "last.png"
    frame.write_bytes(b"png")
    done = _response({"p1": {"status": {"status_str": "success", "completed": True}, "outputs": HISTORY_OUTPUTS}})
    posts = [_response({"name": "mpt_x.png", "subfolder": "", "type": "input"}), _response({"prompt_id": "p1"})]
    with patch.object(comfyui.requests, "post", side_effect=posts) as post,             patch.object(comfyui.requests, "get", return_value=done):
        comfyui.generate_video("smoke", first_frame=str(frame))
    upload, queue = post.call_args_list
    assert upload.args[0] == "http://comfy.test:8188/upload/image"
    sent = queue.kwargs["json"]["prompt"]
    assert sent["9"]["inputs"]["image"] == "mpt_x.png"
    assert sent["1"]["inputs"]["first_frame"] == ["9", 0]


def test_workflow_without_first_frame_placeholder_ignores_the_frame(tmp_path):
    frame = tmp_path / "last.png"
    frame.write_bytes(b"png")
    done = _response({"p1": {"status": {"status_str": "success", "completed": True}, "outputs": HISTORY_OUTPUTS}})
    with patch.object(comfyui.requests, "post", return_value=_response({"prompt_id": "p1"})) as post,             patch.object(comfyui.requests, "get", return_value=done):
        comfyui.generate_video("smoke", first_frame=str(frame))
    assert post.call_count == 1  # no upload


PINNED_WORKFLOW = {
    **CHAINED_WORKFLOW,
    "1": {"class_type": "MiniMaxH3ImageToVideo", "inputs": {
        **CHAINED_WORKFLOW["1"]["inputs"], "last_frame": ["10", 0]}},
    "10": {"class_type": "LoadImage", "inputs": {"image": "{{last_frame}}"}},
}


def test_workflow_drops_the_last_frame_node_when_no_frame_is_given(workflow_file):
    workflow_file.write_text(json.dumps(PINNED_WORKFLOW), encoding="utf-8")
    workflow = comfyui.load_workflow("smoke", first_frame_name="mpt_f.png")
    assert "10" not in workflow
    assert "last_frame" not in workflow["1"]["inputs"]
    assert workflow["9"]["inputs"]["image"] == "mpt_f.png"


def test_workflow_loads_the_uploaded_last_frame(workflow_file):
    workflow_file.write_text(json.dumps(PINNED_WORKFLOW), encoding="utf-8")
    workflow = comfyui.load_workflow("smoke", last_frame_name="mpt_x.png")
    assert workflow["10"]["inputs"]["image"] == "mpt_x.png"
    assert workflow["1"]["inputs"]["last_frame"] == ["10", 0]
    assert "9" not in workflow  # no first frame given


def test_generate_video_refuses_a_last_frame_without_the_placeholder(workflow_file, tmp_path):
    workflow_file.write_text(json.dumps(CHAINED_WORKFLOW), encoding="utf-8")
    frame = tmp_path / "end.png"
    frame.write_bytes(b"png")
    with patch.object(comfyui.requests, "post") as post:
        with pytest.raises(comfyui.ComfyUIError, match=r"\{\{last_frame\}\}"):
            comfyui.generate_video("smoke", last_frame=str(frame))
    post.assert_not_called()


def test_generate_video_uploads_and_sends_the_last_frame(workflow_file, tmp_path):
    workflow_file.write_text(json.dumps(PINNED_WORKFLOW), encoding="utf-8")
    frame = tmp_path / "end.png"
    frame.write_bytes(b"png")
    done = _response({"p1": {"status": {"status_str": "success", "completed": True}, "outputs": HISTORY_OUTPUTS}})
    posts = [_response({"name": "mpt_end.png", "subfolder": "", "type": "input"}), _response({"prompt_id": "p1"})]
    with patch.object(comfyui.requests, "post", side_effect=posts) as post, \
            patch.object(comfyui.requests, "get", return_value=done):
        comfyui.generate_video("smoke", last_frame=str(frame))
    sent = post.call_args_list[1].kwargs["json"]["prompt"]
    assert sent["10"]["inputs"]["image"] == "mpt_end.png"
    assert "9" not in sent


def test_extract_last_frame_returns_the_final_frame(tmp_path):
    from PIL import Image
    from app.utils import utils

    video = tmp_path / "clip.mp4"
    import subprocess
    subprocess.run([
        utils.get_ffmpeg_binary(), "-v", "error", "-y",
        "-f", "lavfi", "-i", "color=c=red:s=64x64:d=1:r=24",
        "-f", "lavfi", "-i", "color=c=blue:s=64x64:d=1:r=24",
        "-filter_complex", "[0][1]concat=n=2:v=1", "-pix_fmt", "yuv420p", str(video),
    ], check=True)
    frame = comfyui.extract_last_frame(str(video))
    red, green, blue = Image.open(frame).convert("RGB").getpixel((32, 32))
    assert blue > 200 and red < 60


def test_material_loop_chains_each_clip_from_the_previous_last_frame(workflow_file, tmp_path):
    workflow_file.write_text(json.dumps(CHAINED_WORKFLOW), encoding="utf-8")
    with patch.object(material.comfyui, "generate_video", side_effect=["http://u/1", "http://u/2"]) as gen,             patch.object(material, "_save_generated_video_with_retry", side_effect=lambda url, *_: f"{tmp_path}/{url[-1]}.mp4"),             patch.object(material.comfyui, "extract_last_frame", side_effect=lambda path: path + ".png"),             patch.object(material, "_get_downloaded_video_duration", return_value=5.0),             patch.object(material, "_persist_material_sources"):
        material.download_videos(
            task_id="t1", search_terms=["a", "b"], source="comfyui",
            audio_duration=10.0, max_clip_duration=5,
        )
    assert [call.kwargs["first_frame"] for call in gen.call_args_list] == ["", f"{tmp_path}/1.mp4.png"]


def test_material_loop_chains_only_continued_shots_and_strips_tags(workflow_file, tmp_path):
    workflow_file.write_text(json.dumps(CHAINED_WORKFLOW), encoding="utf-8")
    urls = ["http://u/1", "http://u/2", "http://u/3"]
    with patch.object(material.comfyui, "generate_video", side_effect=urls) as gen,             patch.object(material, "_save_generated_video_with_retry", side_effect=lambda url, *_: f"{tmp_path}/{url[-1]}.mp4"),             patch.object(material.comfyui, "extract_last_frame", side_effect=lambda path: path + ".png"),             patch.object(material, "_get_downloaded_video_duration", return_value=5.0),             patch.object(material, "_persist_material_sources"):
        material.download_videos(
            task_id="t1", search_terms=["[CUT] wake", "[continue] door", "[CUT] street"],
            source="comfyui", audio_duration=15.0, max_clip_duration=5,
        )
    assert [call.args[0] for call in gen.call_args_list] == ["wake", "door", "street"]
    assert [call.kwargs["first_frame"] for call in gen.call_args_list] == ["", f"{tmp_path}/1.mp4.png", ""]


def _comfyui_task(scene_prompts=None, generated=(), **extra):
    from app.models.schema import VideoParams
    from app.services import llm, state as sm
    from app.services import task as task_service

    params = VideoParams(
        video_subject="fire safety", video_source="comfyui", video_clip_duration=5,
        scene_prompts=scene_prompts, **extra,
    )
    with (
        patch.object(llm, "generate_terms", return_value=list(generated)) as generate_terms,
        patch.object(task_service.material, "download_videos", return_value=["v.mp4"]) as download,
        patch.object(task_service, "save_script_data") as save,
        patch.object(sm.state, "update_task"),
    ):
        task_service.get_video_materials(
            "t", params, ["kw"], audio_duration=10, video_script="Smoke rises..."
        )
    return params, generate_terms, download, save


def test_task_reuses_pinned_scene_prompts_without_asking_the_llm():
    _, generate_terms, download, _ = _comfyui_task(["[CUT] a", " [CONTINUE] b "])
    assert generate_terms.call_count == 0
    assert download.call_args.kwargs["search_terms"] == ["[CUT] a", "[CONTINUE] b"]


def test_task_saves_generated_scene_prompts_for_regenerate():
    params, _, _, save = _comfyui_task(generated=["[CUT] a"])
    assert params.scene_prompts == ["[CUT] a"]
    script, terms, saved = save.call_args.args[1:]
    assert (script, terms, saved.scene_prompts) == ("Smoke rises...", ["kw"], ["[CUT] a"])


def test_blank_pinned_scene_prompts_are_regenerated():
    _, generate_terms, download, _ = _comfyui_task(["", "  "], generated=["[CUT] a"])
    assert generate_terms.call_count == 1
    assert download.call_args.kwargs["search_terms"] == ["[CUT] a"]


def _font():
    import os
    from app.utils import utils
    return os.path.join(utils.font_dir(), "STHeitiMedium.ttc")


def test_draft_card_marks_cuts_and_continues_differently(tmp_path):
    from PIL import Image

    cut = comfyui.draft_card(
        str(tmp_path / "c.png"), index=1, total=2,
        prompt="[CUT] 一个女孩醒来 " + "long text " * 80, size=(1080, 1920), font_path=_font(),
    )
    cont = comfyui.draft_card(
        str(tmp_path / "n.png"), index=2, total=2,
        prompt="she opens the door", size=(1080, 1920), font_path=_font(),
    )
    assert Image.open(cut).size == (1080, 1920)
    assert Image.open(cut).getpixel((5, 5)) != Image.open(cont).getpixel((5, 5))


def test_draft_renders_cards_until_narration_is_covered_without_comfyui(tmp_path):
    from app.models.schema import ImageMotion, VideoAspect

    with patch.object(material.comfyui, "generate_video") as generate_video, \
            patch.object(material.video, "render_image_zoom_video", side_effect=lambda p, *_, **__: p + ".mp4") as render, \
            patch.object(material.utils, "task_dir", return_value=str(tmp_path)):
        paths = material.render_comfyui_draft(
            task_id="t1", prompts=["[CUT] a", "[CONTINUE] b", "[CUT] c"],
            video_aspect=VideoAspect.portrait, clip_duration=5, audio_duration=8,
            font_path=_font(),
        )
    assert len(paths) == 2
    assert generate_video.call_count == 0
    assert render.call_args.args[1] == 5
    assert render.call_args.kwargs["image_motion"] == ImageMotion.static


def test_task_draft_skips_comfyui_and_uses_the_cards():
    from app.services import task as task_service

    with patch.object(task_service.material, "render_comfyui_draft", return_value=["card.mp4"]) as draft, \
            patch.object(config, "app", {}):  # no ComfyUI workflow configured
        params, _, download, _ = _comfyui_task(["[CUT] a"], draft=True)
    assert download.call_count == 0
    assert draft.call_args.kwargs["prompts"] == ["[CUT] a"]
    assert draft.call_args.kwargs["clip_duration"] == 5
    assert draft.call_args.kwargs["audio_duration"] == 10


@pytest.mark.parametrize("draft, failed_stage", [(True, "script"), (False, "preflight")])
def test_only_a_draft_runs_without_a_comfyui_workflow(draft, failed_stage):
    from app.models.schema import VideoParams
    from app.services import task as task_service

    config.app["comfyui_workflow_path"] = ""
    params = VideoParams(video_subject="fire", video_source="comfyui", draft=draft)
    with patch.object(task_service, "generate_script", return_value="") as script, \
            patch.object(task_service, "_mark_task_failed", return_value=None) as fail:
        task_service.start("t", params, stop_at="materials")
    assert fail.call_args.args[1] == failed_stage
    assert script.called is draft


@pytest.mark.parametrize("text", [
    "镜头一 一个年轻女孩在清晨的公寓里醒来阳光透过窗帘照在她的脸上远处是城市的天际线和高楼",
    "a " + "supercalifragilistic-" * 6 + " word",
    "she opens the door " * 20,
])
def test_wrapped_card_lines_fit_inside_the_text_width(text):
    from PIL import Image, ImageDraw, ImageFont

    draw = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    font = ImageFont.truetype(_font(), 45)
    lines = comfyui._wrap(draw, text, font, 900)
    assert all(draw.textlength(line, font=font) <= 900 for line in lines)
    assert "".join(lines).replace(" ", "") == text.replace(" ", "")


STORY_PLAN = {"motions": ["M"], "shots": [{"take": 0, "event": "a"}, {"take": 0, "event": "b"}]}


def _continuous_task(plan=STORY_PLAN, **extra):
    from app.services import llm

    with patch.object(llm, "generate_story_plan", return_value=plan) as planner:
        params, generate_terms, download, save = _comfyui_task(
            story_mode="continuous", generated=["[CUT] montage"], **extra)
    return params, planner, generate_terms, download, save


def test_continuous_task_plans_a_story_and_sends_composed_prompts():
    from app.services.storyboard import compose_prompts

    params, planner, generate_terms, download, save = _continuous_task()
    assert planner.call_args.kwargs["amount"] == 2  # ceil(10s / 5s)
    assert generate_terms.call_count == 0
    assert download.call_args.kwargs["search_terms"] == compose_prompts(STORY_PLAN)
    saved = save.call_args.args[3]
    assert saved.story_plan == STORY_PLAN
    assert saved.scene_prompts == compose_prompts(STORY_PLAN)


def test_continuous_task_reuses_a_pinned_plan_without_the_llm():
    from app.services.storyboard import compose_prompts

    params, planner, _, download, _ = _continuous_task(story_plan=STORY_PLAN)
    assert planner.call_count == 0
    assert download.call_args.kwargs["search_terms"] == compose_prompts(STORY_PLAN)


def test_continuous_task_keeps_the_prompts_its_trial_rendered():
    # A job file's prompts are what the trial showed; recomposing with newer code would change them.
    trial_prompts = ["[CUT] trial a", "[CONTINUE] trial b"]
    params, planner, _, download, _ = _continuous_task(story_plan=STORY_PLAN, scene_prompts=trial_prompts)
    assert planner.call_count == 0
    assert download.call_args.kwargs["search_terms"] == trial_prompts


def test_continuous_task_recomposes_prompts_that_do_not_match_the_plan():
    from app.services.storyboard import compose_prompts

    _, _, _, download, _ = _continuous_task(story_plan=STORY_PLAN, scene_prompts=["[CUT] one shot only"])
    assert download.call_args.kwargs["search_terms"] == compose_prompts(STORY_PLAN)


def test_continuous_task_falls_back_to_scene_prompts_when_planning_fails():
    params, planner, generate_terms, download, _ = _continuous_task(plan={})
    assert generate_terms.call_args.kwargs["scene_prompts"] is True
    assert download.call_args.kwargs["search_terms"] == ["[CUT] montage"]


def test_continuous_task_makes_one_video():
    params, planner, _, download, _ = _continuous_task(video_count=3)
    assert params.video_count == 1
    assert planner.call_args.kwargs["amount"] == 2  # one video's worth of shots


def test_montage_task_does_not_plan_a_story():
    from app.services import llm

    with patch.object(llm, "generate_story_plan") as planner:
        _, generate_terms, _, _ = _comfyui_task(generated=["[CUT] a"])
    assert planner.call_count == 0
    assert generate_terms.call_count == 1


def test_material_loop_records_each_shot_clip(tmp_path):
    urls = iter(["http://u/1", "", "http://u/3"])
    with patch.object(material.comfyui, "generate_video", side_effect=lambda term, **_: next(urls)), \
            patch.object(material, "_save_generated_video_with_retry", side_effect=lambda url, *_: f"{tmp_path}/vid-{url[-1]}.mp4"), \
            patch.object(material.comfyui, "extract_last_frame", return_value=""), \
            patch.object(material, "_get_downloaded_video_duration", return_value=5.0), \
            patch.object(material, "_persist_material_sources"), \
            patch.object(material.task_artifacts, "patch_script_data") as patch_script:
        material.download_videos(
            task_id="t1", search_terms=["a", "b", "c"], source="comfyui",
            audio_duration=10.0, max_clip_duration=5,
        )
    # Full paths: the clips may sit in a shared cache, not the task folder.
    patch_script.assert_any_call(
        "t1", shot_clips=[f"{tmp_path}/vid-1.mp4", "", f"{tmp_path}/vid-3.mp4"])


def test_continuous_task_pins_a_random_bgm_file():
    from app.models.schema import VideoParams
    from app.services import task as task_service

    params = VideoParams(video_subject="s", video_source="comfyui", story_mode="continuous",
                         bgm_type="random", bgm_file="")
    with patch.object(task_service.video, "get_bgm_file", return_value="/songs/output003.mp3"), \
            patch.object(task_service.task_artifacts, "patch_script_data") as save:
        task_service._pin_continuous_bgm("t", params, "script", ["kw"])
    assert params.bgm_file == "/songs/output003.mp3"
    assert save.call_args.kwargs["params"].bgm_file == "/songs/output003.mp3"


def test_montage_task_keeps_random_bgm_random():
    from app.models.schema import VideoParams
    from app.services import task as task_service

    params = VideoParams(video_subject="s", video_source="comfyui", bgm_type="random", bgm_file="")
    with patch.object(task_service.task_artifacts, "patch_script_data") as save:
        task_service._pin_continuous_bgm("t", params, "script", ["kw"])
    assert params.bgm_file == "" and save.call_count == 0


def test_pinning_random_bgm_keeps_the_shot_clips(tmp_path, monkeypatch):
    from app.models.schema import VideoParams
    from app.services import task as task_service
    from app.utils import utils

    monkeypatch.setattr(utils, "task_dir", lambda sub="": str(tmp_path / sub))
    (tmp_path / "t").mkdir()
    (tmp_path / "t" / "script.json").write_text(json.dumps(
        {"script": "s", "search_terms": ["kw"], "params": {}, "shot_clips": ["vid-1.mp4"],
         "material_sources": [{"provider": "comfyui"}]}), encoding="utf-8")
    params = VideoParams(video_subject="s", video_source="comfyui", story_mode="continuous",
                         bgm_type="random", bgm_file="")
    with patch.object(task_service.video, "get_bgm_file", return_value="/songs/output003.mp3"):
        task_service._pin_continuous_bgm("t", params, "s", ["kw"])
    saved = json.loads((tmp_path / "t" / "script.json").read_text(encoding="utf-8"))
    assert saved["shot_clips"] == ["vid-1.mp4"]
    assert saved["material_sources"] == [{"provider": "comfyui"}]
    assert saved["params"]["bgm_file"] == "/songs/output003.mp3"


def test_continuous_task_replans_when_the_supplied_plan_is_malformed():
    from app.services.storyboard import compose_prompts

    bad = {"motions": ["M"], "shots": [{"take": 2, "event": "a"}]}
    params, planner, _, download, _ = _continuous_task(story_plan=bad)
    assert planner.call_count == 1
    assert download.call_args.kwargs["search_terms"] == compose_prompts(STORY_PLAN)


# The conftest stubs save_job_file for every test; this keeps the real one to test it.
_REAL_SAVE_JOB_FILE = comfyui.save_job_file
_REAL_SAVE_FINAL_VIDEO = comfyui.save_final_video


def test_a_clip_is_saved_as_shot_n_of_x_in_the_task_folder():
    workflow = comfyui.load_workflow("x", save_as=comfyui.clip_name("t1", 3, 12))
    assert workflow["2"]["inputs"]["filename_prefix"] == "MoneyPrinterTurbo/t1/MoneyPrinterTurbo_03of12"


def test_trial_lowers_megapixels_and_literal_sizes_but_not_links(workflow_file):
    workflow_file.write_text(json.dumps({
        "1": {"class_type": "V", "inputs": {"prompt": "{{prompt}}", "width": ["7", 0], "height": ["7", 1]}},
        "7": {"class_type": "ResolutionSelector", "inputs": {"megapixels": 0.4}},
        "8": {"class_type": "EmptyLatent", "inputs": {"width": 1088, "height": 1920}},
    }), encoding="utf-8")
    workflow = comfyui.load_workflow("x", trial=True)
    assert workflow["7"]["inputs"]["megapixels"] == comfyui.TRIAL_MEGAPIXELS
    assert workflow["1"]["inputs"]["width"] == ["7", 0]
    width, height = workflow["8"]["inputs"]["width"], workflow["8"]["inputs"]["height"]
    assert width % 32 == 0 and height % 32 == 0
    assert width * height <= comfyui.TRIAL_MEGAPIXELS * 1_000_000
    assert comfyui.load_workflow("x")["7"]["inputs"]["megapixels"] == 0.4


def test_job_file_is_uploaded_into_the_task_output_folder():
    with patch.object(comfyui.requests, "post", return_value=SimpleNamespace(raise_for_status=lambda: None)) as post:
        _REAL_SAVE_JOB_FILE("t1", {"schema": "s", "params": {"video_subject": "boat"}})
    assert post.call_args.args[0] == "http://comfy.test:8188/upload/image"
    name, data, _ = post.call_args.kwargs["files"]["image"]
    assert name == comfyui.JOB_FILE_NAME
    assert json.loads(data)["params"]["video_subject"] == "boat"
    assert post.call_args.kwargs["data"] == {
        "type": "output", "subfolder": "MoneyPrinterTurbo/t1", "overwrite": "true"}


def test_job_file_failure_does_not_fail_the_task():
    with patch.object(comfyui.requests, "post", side_effect=requests.ConnectionError("down")):
        _REAL_SAVE_JOB_FILE("t1", {})


def test_final_video_is_uploaded_next_to_its_clips(tmp_path):
    video = tmp_path / "final-1.mp4"
    video.write_bytes(b"mp4")
    with patch.object(comfyui.requests, "post", return_value=SimpleNamespace(raise_for_status=lambda: None)) as post:
        _REAL_SAVE_FINAL_VIDEO("t1", str(video), 1, trial=True)
    name, data, mime = post.call_args.kwargs["files"]["image"]
    assert (name, mime) == ("MoneyPrinterTurbo_trial_final-1.mp4", "video/mp4")
    assert post.call_args.kwargs["data"]["subfolder"] == "MoneyPrinterTurbo/t1"
    assert comfyui.final_video_name(2) == "MoneyPrinterTurbo_final-2.mp4"


def test_final_video_copy_failure_does_not_fail_the_task(tmp_path):
    _REAL_SAVE_FINAL_VIDEO("t1", str(tmp_path / "missing.mp4"))
    video = tmp_path / "final-1.mp4"
    video.write_bytes(b"mp4")
    with patch.object(comfyui.requests, "post", side_effect=requests.ConnectionError("down")):
        _REAL_SAVE_FINAL_VIDEO("t1", str(video))


def test_a_trial_clip_is_prefixed_so_the_full_render_keeps_it():
    assert comfyui.clip_name("job", 3, 12, trial=True) == "MoneyPrinterTurbo/job/MoneyPrinterTurbo_trial_03of12"


def test_material_loop_names_each_shot_n_of_x_in_the_job_folder_and_passes_trial(tmp_path):
    with patch.object(material.comfyui, "generate_video", return_value="http://u/1") as gen, \
            patch.object(material, "_save_generated_video_with_retry", return_value=f"{tmp_path}/1.mp4"), \
            patch.object(material, "_get_downloaded_video_duration", return_value=5.0), \
            patch.object(material, "_persist_material_sources"):
        material.download_videos(
            task_id="t1", search_terms=["a", "b"], source="comfyui",
            audio_duration=9.0, max_clip_duration=5, comfyui_trial=True, comfyui_job_id="job",
        )
    assert [c.kwargs["save_as"] for c in gen.call_args_list] == [
        "MoneyPrinterTurbo/job/MoneyPrinterTurbo_trial_01of02",
        "MoneyPrinterTurbo/job/MoneyPrinterTurbo_trial_02of02"]
    assert all(c.kwargs["trial"] is True for c in gen.call_args_list)


def test_task_leaves_an_importable_job_file_before_rendering_clips():
    from app.models.schema import VideoParams
    from app.services import state as sm
    from app.services import task as task_service

    params = VideoParams(video_subject="boat", video_source="comfyui", trial=True,
                         scene_prompts=["[CUT] A paper boat sets off."])
    order = []
    with (
        patch.object(task_service.comfyui, "save_job_file",
                     side_effect=lambda task_id, payload: order.append(("job", task_id, payload))),
        patch.object(task_service.material, "download_videos",
                     side_effect=lambda **kw: order.append(("clips", kw)) or ["a.mp4"]),
        patch.object(sm.state, "update_task"),
    ):
        task_service.get_video_materials("t", params, [], audio_duration=5, video_script="A boat...")

    (_, job_id, payload), (_, clips) = order
    assert job_id == "t"
    assert payload["schema"] == "moneyprinterturbo.settings-preset"
    assert payload["params"]["video_script"] == "A boat..."
    assert payload["params"]["trial"] is True
    assert payload["params"]["scene_prompts"] == ["[CUT] A paper boat sets off."]
    # The job file names its own folder, so importing it renders into the same one.
    assert payload["params"]["job_id"] == "t"
    assert clips["comfyui_trial"] is True
    assert clips["comfyui_job_id"] == "t"


def test_a_rerun_of_a_job_file_renders_into_the_jobs_folder():
    from app.models.schema import VideoParams
    from app.services import state as sm
    from app.services import task as task_service

    params = VideoParams(video_subject="boat", video_source="comfyui", job_id="trial-task",
                         scene_prompts=["[CUT] A paper boat sets off."])
    with (
        patch.object(task_service.comfyui, "save_job_file") as save,
        patch.object(task_service.material, "download_videos", return_value=["a.mp4"]) as download,
        patch.object(sm.state, "update_task"),
    ):
        task_service.get_video_materials("full-task", params, [], audio_duration=5, video_script="A boat...")
    assert save.call_args.args[0] == "trial-task"
    assert download.call_args.kwargs["comfyui_job_id"] == "trial-task"


def test_a_draft_leaves_no_job_file():
    from app.models.schema import VideoParams
    from app.services import state as sm
    from app.services import task as task_service

    params = VideoParams(video_subject="boat", video_source="comfyui", draft=True,
                         scene_prompts=["[CUT] A paper boat sets off."])
    with (
        patch.object(task_service.comfyui, "save_job_file") as save,
        patch.object(task_service.material, "render_comfyui_draft", return_value=["d.mp4"]),
        patch.object(sm.state, "update_task"),
    ):
        task_service.get_video_materials("t", params, [], audio_duration=5, video_script="A boat...")
    save.assert_not_called()


UPSCALE_WORKFLOW = {
    "1": {"class_type": "LoadVideo", "inputs": {"file": "{{video}}"}},
    "7": {"class_type": "SaveVideo", "inputs": {"video": ["1", 0], "filename_prefix": "x"}},
}


@pytest.fixture
def upscale_workflow(tmp_path):
    path = tmp_path / "upscale_api.json"
    path.write_text(json.dumps(UPSCALE_WORKFLOW), encoding="utf-8")
    config.app["comfyui_upscale_workflow_path"] = str(path)
    return path


def test_upscale_uploads_the_trial_clip_and_saves_under_the_shot_name(tmp_path, upscale_workflow):
    clip = tmp_path / "trial.mp4"
    clip.write_bytes(b"mp4")
    # ComfyUI lists the LoadVideo input first; it must not be taken for the result.
    outputs = {"1": {"images": [{"filename": "mpt_up.mp4", "subfolder": "", "type": "input"}]},
               **HISTORY_OUTPUTS}
    done = _response({"p1": {"status": {"status_str": "success", "completed": True}, "outputs": outputs}})
    posts = [_response({"name": "mpt_up.mp4"}), _response({"prompt_id": "p1"})]
    with patch.object(comfyui.requests, "post", side_effect=posts) as post, \
            patch.object(comfyui.requests, "get", return_value=done):
        url = comfyui.upscale_video(str(clip), save_as="MoneyPrinterTurbo/job/MoneyPrinterTurbo_01of02")
    upload, queued = post.call_args_list
    name, _, mime = upload.kwargs["files"]["image"]
    assert name.endswith(".mp4") and mime == "video/mp4"
    workflow = queued.kwargs["json"]["prompt"]
    assert workflow["1"]["inputs"]["file"] == "mpt_up.mp4"
    assert workflow["7"]["inputs"]["filename_prefix"] == "MoneyPrinterTurbo/job/MoneyPrinterTurbo_01of02"
    assert "filename=mpt_00001_.mp4" in url and "type=output" in url


def test_upscale_workflow_without_video_placeholder_is_rejected(tmp_path, upscale_workflow):
    upscale_workflow.write_text(json.dumps({"1": {"class_type": "LoadVideo", "inputs": {"file": "a.mp4"}}}),
                                encoding="utf-8")
    with pytest.raises(comfyui.ComfyUIError, match="placeholder"):
        comfyui.upscale_video(str(tmp_path / "trial.mp4"))


def _trial_board(tmp_path, prompts, *, trial=True):
    from app.models.schema import VideoParams

    clips = []
    for number in range(len(prompts)):
        clip = tmp_path / f"trial{number}.mp4"
        clip.write_bytes(b"mp4")
        clips.append(str(clip))
    return {"prompts": ["composed with newer wording"] * len(prompts), "clips": clips,
            "params": VideoParams(video_subject="boat", trial=trial, scene_prompts=prompts)}


def test_a_full_rerun_upscales_only_the_trial_shots_whose_prompt_is_unchanged(tmp_path, upscale_workflow):
    board = _trial_board(tmp_path, ["[CUT] a", "[CONTINUE] b"])
    with patch.object(material.storyboard, "load", return_value=board) as load:
        clips = material._trial_clips("full", "job", ["[CUT] a", "[CONTINUE] b edited", "[CUT] c"], False)
    load.assert_called_once_with("job")
    # Matched against the prompts the trial rendered, not the plan composed again.
    assert clips == [board["clips"][0], "", ""]


def test_no_trial_clips_for_a_trial_a_first_run_a_full_job_or_without_the_upscale_workflow(
        tmp_path, upscale_workflow):
    board = _trial_board(tmp_path, ["[CUT] a"])
    with patch.object(material.storyboard, "load", return_value=board):
        assert material._trial_clips("full", "job", ["[CUT] a"], True) == []
        assert material._trial_clips("job", "job", ["[CUT] a"], False) == []
    with patch.object(material.storyboard, "load", return_value=_trial_board(tmp_path, ["[CUT] a"], trial=False)):
        assert material._trial_clips("full", "job", ["[CUT] a"], False) == []
    config.app["comfyui_upscale_workflow_path"] = ""
    with patch.object(material.storyboard, "load", return_value=board):
        assert material._trial_clips("full", "job", ["[CUT] a"], False) == []


def test_material_loop_upscales_trial_clips_and_generates_the_rest(tmp_path):
    with patch.object(material, "_trial_clips", return_value=["trial1.mp4", "", "trial3.mp4"]), \
            patch.object(material.comfyui, "upscale_video", side_effect=["http://u/1", ""]) as upscale, \
            patch.object(material.comfyui, "generate_video", return_value="http://g") as gen, \
            patch.object(material, "_save_generated_video_with_retry", return_value=f"{tmp_path}/c.mp4"), \
            patch.object(material, "_get_downloaded_video_duration", return_value=5.0), \
            patch.object(material, "_persist_material_sources"):
        material.download_videos(
            task_id="full", search_terms=["[CUT] a", "[CUT] b", "[CUT] c"], source="comfyui",
            audio_duration=14.0, max_clip_duration=5, comfyui_job_id="job",
        )
    assert [c.args[0] for c in upscale.call_args_list] == ["trial1.mp4", "trial3.mp4"]
    assert upscale.call_args_list[0].kwargs["save_as"] == "MoneyPrinterTurbo/job/MoneyPrinterTurbo_01of03"
    # Shot 2 had no trial clip; shot 3's upscale failed, so it is generated instead.
    assert [c.args[0] for c in gen.call_args_list] == ["b", "c"]
