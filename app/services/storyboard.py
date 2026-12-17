"""Continuous-story storyboard for the ComfyUI source.

A plan is ``{"motions": [str], "shots": [{"take": int, "event": str}]}``: each
take (a run of shots with the same ``take``) has one motion line, and each shot
one event happening around the moving subject. The first shot of a take is a
cut; the rest continue from the previous clip's last frame.
"""

import copy
import json
import os
import shutil

from app.models.schema import VideoConcatMode, VideoParams
from app.services import comfyui
from app.utils import utils

NO_MUSIC = "Ambient sound only, no music."
# The finale leaves out the motion line: its "never stops" makes the model undo the ending
# and run on back to the first frame. The camera is written out instead (the planner always
# uses this one), or the model loses the direction of travel and reverses the shot.
FINALE = ("The camera stays low ahead of the subject, looking back at it as it comes toward the "
          "camera. This is the final shot: the ending happens once and is final, the subject does "
          "not reappear, and the camera comes to rest and holds on the empty spot until the shot ends.")

# A continued shot already starts from the previous clip's last frame, which fixes the look.
# Repeating the take's full motion line drowned out the event, so every clip came out the
# same; this short reminder keeps the motion going while the event leads.
CONTINUE_MOTION = ("It stays in view and keeps moving toward the low camera without stopping, "
                   "in the same place and light; nothing ends its journey yet.")


def is_valid_plan(plan) -> bool:
    """A plan every storyboard function can use: plans also arrive from the API and old files."""
    if not isinstance(plan, dict):
        return False
    motions, shots = plan.get("motions"), plan.get("shots")
    if not isinstance(motions, list) or not isinstance(shots, list) or not shots:
        return False
    if not all(isinstance(motion, str) and motion.strip() for motion in motions):
        return False
    return all(
        isinstance(shot, dict) and isinstance(shot.get("take"), int)
        and 0 <= shot["take"] < len(motions)
        and isinstance(shot.get("event"), str) and shot["event"].strip()
        for shot in shots
    )


def compose_prompts(plan: dict) -> list[str]:
    prompts = []
    previous_take = None
    last = len(plan["shots"]) - 1
    for index, shot in enumerate(plan["shots"]):
        take = shot["take"]
        continues = take == previous_take
        tag = comfyui.CONTINUE_TAG if continues else comfyui.CUT_TAG
        # A cut sets the scene with the full motion line; a continued shot takes its look
        # from the previous clip's last frame, and a continued finale must stop moving. The
        # shot before the finale keeps the full line: with the short reminder the model ran
        # ahead and ended the journey there, leaving the finale nothing to end.
        if not continues or index == last - 1:
            motion = plan["motions"][take]
        else:
            motion = "" if index == last else CONTINUE_MOTION
        ending = FINALE if index == last else ""
        prompts.append(" ".join(filter(None, [tag, shot["event"], motion, ending, NO_MUSIC])))
        previous_take = take
    return prompts


def take_end(plan: dict, index: int) -> int:
    """The exclusive index where the take holding shot ``index`` ends."""
    shots = plan["shots"]
    end = index + 1
    while end < len(shots) and shots[end]["take"] == shots[index]["take"]:
        end += 1
    return end


class StoryboardError(ValueError):
    """A storyboard action was refused; the message is for the user."""


def _read(task_id: str) -> dict | None:
    from app.services import task_artifacts

    try:
        with open(task_artifacts._script_file(task_id), encoding="utf-8") as file:
            payload = json.load(file)
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def has_storyboard(script_data: dict | None) -> bool:
    """Whether a loaded script.json is a rendered continuous ComfyUI story."""
    raw = (script_data or {}).get("params") if isinstance(script_data, dict) else None
    if not isinstance(raw, dict) or not isinstance(script_data.get("shot_clips"), list):
        return False
    return (raw.get("video_source") == "comfyui" and raw.get("story_mode") == "continuous"
            and not raw.get("draft") and is_valid_plan(raw.get("story_plan")))


def load(task_id: str) -> dict | None:
    """The task's storyboard, or None unless it is a rendered continuous ComfyUI story."""
    payload = _read(task_id)
    if not has_storyboard(payload):
        return None
    clips = payload["shot_clips"]
    try:
        params = VideoParams(**payload["params"])
    except ValueError:
        return None
    plan = params.story_plan
    folder = utils.task_dir(task_id)
    return {
        "plan": plan,
        "prompts": compose_prompts(plan),
        "clips": [
            os.path.join(folder, clips[i]) if i < len(clips) and clips[i] else ""
            for i in range(len(plan["shots"]))
        ],
        "params": params,
        "script": str(payload.get("script") or params.video_script or ""),
    }


def _require(task_id: str) -> dict:
    board = load(task_id)
    if board is None:
        raise StoryboardError("this task has no storyboard")
    return board


def _write(task_id: str, **changes) -> None:
    """Update script.json: ``params`` entries are merged into the saved params."""
    from app.services import task_artifacts

    with task_artifacts._script_lock(task_id):
        payload = _read(task_id) or {}
        payload.setdefault("params", {}).update(changes.pop("params", {}))
        payload.update(changes)
        task_artifacts._write_json_atomic(task_artifacts._script_file(task_id), payload)


def adopt_clips(task_id: str) -> None:
    """Copy a finished render's clips into the task folder and record them by name.

    Clips may be saved to a shared cache that is cleaned up later; the storyboard
    must keep its own copies to redo and rebuild from.
    """
    payload = _read(task_id) or {}
    folder = utils.task_dir(task_id)
    adopted = []
    for clip in payload.get("shot_clips") or []:
        clip = str(clip or "")
        if not clip or not os.path.dirname(clip):
            adopted.append(clip)
            continue
        source = os.path.abspath(clip)
        if not os.path.isfile(source):
            adopted.append("")
            continue
        name = os.path.basename(source)
        for path in (source, f"{os.path.splitext(source)[0]}.last.png"):
            target = os.path.join(folder, os.path.basename(path))
            if os.path.isfile(path) and os.path.abspath(target) != path:
                shutil.copy2(path, target)
        adopted.append(name)
    _write(task_id, shot_clips=adopted)


def set_event(task_id: str, index: int, event: str) -> None:
    event = (event or "").strip()
    if not event:
        raise StoryboardError("a shot's event cannot be empty")
    plan = copy.deepcopy(_require(task_id)["plan"])
    plan["shots"][index]["event"] = event
    _write(task_id, params={"story_plan": plan, "scene_prompts": compose_prompts(plan)})


def _last_frame(clip: str) -> str:
    frame = f"{os.path.splitext(clip)[0]}.last.png"
    return frame if os.path.isfile(frame) else comfyui.extract_last_frame(clip)


def _first_frame(board: dict, index: int) -> str:
    """The previous clip's last frame if this shot continues it, else ""."""
    shots = board["plan"]["shots"]
    if index == 0 or shots[index - 1]["take"] != shots[index]["take"]:
        return ""
    previous = board["clips"][index - 1]
    return _last_frame(previous) if previous else ""


def _render(task_id: str, board: dict, index: int, *, first_frame: str, last_frame: str = "") -> str:
    from app.services import material, task

    # scene_prompts records what each clip was rendered with: a rerun renders those, and
    # upscales a trial's clip only when its prompt still matches.
    prompts = rendered_prompts(board)
    prompts[index] = board["prompts"][index]
    params = board["params"].model_copy(update={"scene_prompts": prompts})
    # The job file in ComfyUI's output follows edited events, so importing it reruns this story.
    task.save_comfyui_job_file(task_id, params, board["script"])
    _, prompt = comfyui.split_shot(board["prompts"][index])
    url = comfyui.generate_video(
        prompt, first_frame=first_frame, last_frame=last_frame, trial=board["params"].trial,
        save_as=comfyui.clip_name(board["params"].job_id or task_id, index + 1, len(board["prompts"]),
                                  trial=board["params"].trial),
    )
    path = material._save_generated_video_with_retry(url, utils.task_dir(task_id), "comfyui") if url else ""
    if not path:
        raise StoryboardError(f"ComfyUI could not render shot {index + 1}")
    comfyui.extract_last_frame(path)
    clips = [os.path.basename(clip) for clip in board["clips"]]
    clips[index] = os.path.basename(path)
    while clips and not clips[-1]:
        clips.pop()
    _write(task_id, shot_clips=clips, params={"scene_prompts": prompts})
    board["clips"][index] = path
    board["params"] = params
    return path


def rendered_prompts(board: dict) -> list[str]:
    """The prompt each shot's clip was rendered with. The plan's composed prompts can
    differ: composing wording changes between versions."""
    saved = list(board["params"].scene_prompts or [])
    return saved if len(saved) == len(board["prompts"]) else list(board["prompts"])


def redo_shot(task_id: str, index: int) -> str:
    """Render the shot again between its fixed first and last frames, so later clips still join."""
    board = _require(task_id)
    clip = board["clips"][index]
    if not clip:
        raise StoryboardError(f"shot {index + 1} has no clip to redo; use Redo from here")
    if not comfyui.uses_last_frame():
        raise StoryboardError(
            f"the ComfyUI workflow has no {comfyui.LAST_FRAME_PLACEHOLDER} node, "
            "so a clip cannot be redone with its ending kept; use Redo from here"
        )
    end = _last_frame(clip)
    if not end:
        raise StoryboardError(f"cannot read the last frame of shot {index + 1}")
    return _render(task_id, board, index, first_frame=_first_frame(board, index), last_frame=end)


def redo_from(task_id: str, index: int) -> list[str]:
    """Render this shot and every later shot of its take, chained as in a full render."""
    board = _require(task_id)
    return [
        _render(task_id, board, i, first_frame=_first_frame(board, i))
        for i in range(index, take_end(board["plan"], index))
    ]


def rebuild(task_id: str) -> str:
    """Reassemble the final video from the current clips, narration, subtitles and music."""
    from app.models import const
    from app.services import state as sm, task

    board = _require(task_id)
    folder = utils.task_dir(task_id)
    audio = os.path.join(folder, "audio.mp3")
    if not os.path.isfile(audio):
        raise StoryboardError("the task's narration audio is missing, so it cannot be rebuilt")
    clips = [clip for clip in board["clips"] if clip]
    if not clips:
        raise StoryboardError("the storyboard has no clips to rebuild from")
    params = board["params"]
    subtitle = os.path.join(folder, "subtitle.srt")
    combined = os.path.join(folder, "combined-1.mp4")
    final = os.path.join(folder, "final-1.mp4")
    # None keeps the normal custom/random resolution (a continuous story pins its pick);
    # a paid provider's track is reused from the first render, never generated again.
    bgm_override = None
    provider = task._VIDEO_MUSIC_PROVIDERS.get(params.bgm_type)
    if provider:
        kept = os.path.join(folder, f"{params.bgm_type}-bgm-1{provider['suffix']}")
        bgm_override = kept if os.path.isfile(kept) else ""
    task._render_backend.combine_videos(
        combined_video_path=combined,
        video_paths=clips,
        audio_file=audio,
        video_aspect=params.video_aspect,
        video_fit_mode=params.video_fit_mode,
        video_concat_mode=VideoConcatMode.sequential,
        video_transition_mode=params.video_transition_mode,
        max_clip_duration=params.video_clip_duration,
        threads=params.n_threads,
        clip_speed=params.video_clip_speed,
        finish_last_clip=True,
    )
    task._render_backend.generate_video(
        video_path=combined,
        audio_path=audio,
        subtitle_path=subtitle if os.path.isfile(subtitle) else "",
        output_file=final,
        params=params,
        bgm_file_override=bgm_override,
    )
    comfyui.save_final_video(params.job_id or task_id, final, trial=params.trial)
    sm.state.update_task(
        task_id, state=const.TASK_STATE_COMPLETE, progress=100,
        videos=[final], combined_videos=[combined],
    )
    return final
