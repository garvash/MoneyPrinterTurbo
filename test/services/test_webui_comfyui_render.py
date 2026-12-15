"""Real renders of the ComfyUI controls, the provider settings and the Storyboard dialog."""

from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from app.config import config
from app.services import storyboard

WEBUI = Path(__file__).parents[2] / "webui/Main.py"
VALUES = {
    "video_source": "comfyui",
    "comfyui_workflow_path": "C:/synthetic/workflow_api.json",
}
PLAN = {"motions": ["A paper boat flows downstream."],
        "shots": [{"take": 0, "event": "A leaf drifts past."}, {"take": 0, "event": "It drops."}]}


def _app():
    app = AppTest.from_file(str(WEBUI), default_timeout=60)
    app.session_state["ui_language"] = "en"
    return app


def test_comfyui_source_shows_draft_trial_and_continuous_and_its_settings():
    with patch.object(config, "app", dict(VALUES)), \
            patch.object(config, "try_save_config", return_value=True):
        app = _app()
        app.run()
        assert not app.exception
        keys = {box.key for box in app.checkbox}
        assert {"comfyui_draft_checkbox", "comfyui_trial_checkbox",
                "comfyui_continuous_checkbox"} <= keys

        app.session_state["settings_dialog_open"] = True
        app.session_state["settings_dialog_target_tab"] = "video"
        app.session_state["settings_material_providers"] = {"ai_video": "comfyui"}
        app.run()
        assert not app.exception
        assert app.text_input(key="comfyui_workflow_path_input").value == VALUES["comfyui_workflow_path"]


def test_storyboard_dialog_lists_each_shot_with_its_actions():
    board = {"plan": PLAN, "prompts": storyboard.compose_prompts(PLAN), "clips": ["", ""],
             "params": None, "script": "narration"}
    with patch.object(config, "app", dict(VALUES)), \
            patch.object(config, "try_save_config", return_value=True), \
            patch.object(storyboard, "load", return_value=board), \
            patch("app.services.comfyui.uses_last_frame", return_value=True):
        app = _app()
        app.session_state["storyboard_task_id"] = "t1"
        app.run()
        assert not app.exception
        events = [area.value for area in app.text_area if str(area.key).startswith("storyboard_event_t1_")]
        assert events == ["A leaf drifts past.", "It drops."]
        assert any(str(button.key) == "storyboard_rebuild_t1" for button in app.button)
