"""The Storyboard dialog of a continuous ComfyUI story: edit events, redo clips, rebuild."""

import os

import streamlit as st

from app.models import const
from app.services import comfyui, state as sm, storyboard, webui_task


def queue_storyboard(task_id):
    # Like a restore, the dialog opens from the main page, not inside the task list fragment.
    st.session_state["storyboard_task_id"] = task_id
    st.session_state["task_manager_popover_nonce"] = (
        st.session_state.get("task_manager_popover_nonce", 0) + 1
    )
    st.rerun(scope="app")


def dismiss_storyboard_dialog():
    st.session_state.pop("storyboard_task_id", None)


def _refresh_seconds(busy):
    # Each refresh re-sends every shot's clip, so poll only while an action runs.
    return 2 if busy else None


def render_storyboard_dialog(task_id, *, tr):
    busy = webui_task.is_generation_active(task_id)
    st.fragment(_render_storyboard, run_every=_refresh_seconds(busy))(task_id, busy, tr=tr)


def _render_storyboard(task_id, was_busy, *, tr):
    """Shots of a continuous story with Redo, Redo from here and Rebuild."""
    busy = webui_task.is_generation_active(task_id)
    if was_busy and not busy:
        # The action finished: redraw once with the new clips, and stop polling.
        st.rerun(scope="app")
    board = storyboard.load(task_id)
    if board is None:
        st.info(tr("Task Restore Failed"))
        return
    if busy:
        st.info(tr("Storyboard Busy"))
    task_state = sm.state.get_task(task_id) or {}
    if task_state.get("state") == const.TASK_STATE_FAILED and task_state.get("error"):
        st.error(task_state["error"])
    can_pin = comfyui.uses_last_frame()
    shots = board["plan"]["shots"]
    for index, (shot, prompt, clip) in enumerate(zip(shots, board["prompts"], board["clips"])):
        if index == 0 or shots[index - 1]["take"] != shot["take"]:
            st.markdown(f"**{tr('Storyboard Motion Line')}**")
            st.caption(board["plan"]["motions"][shot["take"]])
        tag = comfyui.CONTINUE_TAG if prompt.startswith(comfyui.CONTINUE_TAG) else comfyui.CUT_TAG
        with st.container(border=True):
            st.caption(f"{index + 1} / {len(shots)}  {tag}")
            video_col, text_col = st.columns([1, 2])
            if clip and os.path.isfile(clip):
                video_col.video(clip)
            else:
                video_col.info(tr("Storyboard Shot Missing"))
            event = text_col.text_area(
                tr("Storyboard Save Event"), value=shot["event"],
                key=f"storyboard_event_{task_id}_{index}", label_visibility="collapsed",
            )
            save_col, redo_col, from_col = text_col.columns(3)
            if save_col.button(tr("Storyboard Save Event"), key=f"storyboard_save_{task_id}_{index}",
                               disabled=busy or event.strip() == shot["event"]):
                try:
                    storyboard.set_event(task_id, index, event)
                    st.rerun(scope="fragment")
                except storyboard.StoryboardError as exc:
                    st.error(str(exc))
            redo_help = None if can_pin else tr("Storyboard Needs Last Frame")
            if redo_col.button(tr("Storyboard Redo"), key=f"storyboard_redo_{task_id}_{index}",
                               disabled=busy or not can_pin or not clip, help=redo_help):
                _submit(task_id, "redo", index)
            if from_col.button(tr("Storyboard Redo From Here"), key=f"storyboard_from_{task_id}_{index}",
                               disabled=busy):
                _submit(task_id, "redo_from", index)
    if st.button(tr("Storyboard Rebuild"), key=f"storyboard_rebuild_{task_id}", type="primary",
                 disabled=busy, use_container_width=True):
        _submit(task_id, "rebuild")


def _submit(task_id, action, index=None):
    try:
        webui_task.submit_storyboard_job(task_id, action, index)
    except storyboard.StoryboardError as exc:
        st.error(str(exc))
        return
    # A full rerun reopens the dialog, which then polls while the action runs.
    st.rerun(scope="app")
