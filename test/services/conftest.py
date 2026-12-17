import pytest

from app.services import comfyui


@pytest.fixture(autouse=True)
def _no_comfyui_job_file(monkeypatch):
    """Tests must never upload a job file or video into the ComfyUI running on the developer's machine."""
    monkeypatch.setattr(comfyui, "save_job_file", lambda task_id, payload: None)
    monkeypatch.setattr(comfyui, "save_final_video", lambda *args, **kwargs: None)
