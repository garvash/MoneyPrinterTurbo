from unittest.mock import patch

import pytest

from app.models import const
from app.services import storyboard, webui_task
from app.services import state as sm


@pytest.fixture
def inline_queue():
    """Run queued jobs at once, so the job's outcome is visible after submit."""
    with patch.object(webui_task._task_manager, "add_task",
                      side_effect=lambda func, **kwargs: func(**kwargs)):
        yield


def _state(task_id):
    return sm.state.get_task(task_id) or {}


def test_storyboard_job_success_leaves_the_task_complete_and_idle(inline_queue):
    with patch.object(storyboard, "redo_shot") as redo:
        webui_task.submit_storyboard_job("sb-ok", "redo", 2)
    redo.assert_called_once_with("sb-ok", 2)
    assert _state("sb-ok")["state"] == const.TASK_STATE_COMPLETE
    assert not webui_task.is_generation_active("sb-ok")


def test_storyboard_job_refusal_marks_the_task_failed_with_its_message(inline_queue):
    with patch.object(storyboard, "rebuild", side_effect=storyboard.StoryboardError("no audio")):
        webui_task.submit_storyboard_job("sb-bad", "rebuild")
    task = _state("sb-bad")
    assert task["state"] == const.TASK_STATE_FAILED
    assert task["error"] == "no audio"
    assert not webui_task.is_generation_active("sb-bad")


def test_storyboard_job_is_refused_while_the_task_is_busy():
    with patch.object(webui_task._task_manager, "add_task") as add_task:
        webui_task.submit_storyboard_job("sb-busy", "redo_from", 0)
        assert webui_task.is_generation_active("sb-busy")
        with pytest.raises(storyboard.StoryboardError):
            webui_task.submit_storyboard_job("sb-busy", "rebuild")
    assert add_task.call_count == 1
    with webui_task._submission_lock:
        webui_task._active_submissions.pop("storyboard:sb-busy", None)


def test_unknown_storyboard_action_is_rejected():
    with pytest.raises(ValueError):
        webui_task.submit_storyboard_job("sb-x", "delete")
