"""Local ComfyUI text-to-video material source.

The user exports their video workflow in ComfyUI's API format and puts the
literal text ``{{prompt}}`` where the scene prompt goes. Each script keyword is
substituted in, queued on ``/prompt``, polled on ``/history`` and downloaded
through ``/view``.
"""

import json
import os
import subprocess
import time
import uuid
from typing import Any
from urllib.parse import urlencode

import requests
from loguru import logger

from app.config import config
from app.services import generation_progress
from app.utils import utils

DEFAULT_BASE_URL = "http://127.0.0.1:8188"
DEFAULT_TIMEOUT_SECONDS = 1800
PROMPT_PLACEHOLDER = "{{prompt}}"
# Optional: a LoadImage node set to this chains each clip from the previous
# clip's last frame. The first clip has no previous frame, so the node is dropped.
FIRST_FRAME_PLACEHOLDER = "{{first_frame}}"
# Optional: a LoadImage node set to this pins a redone clip's ending, so the clips
# after it still join. Without a frame the node is dropped too.
LAST_FRAME_PLACEHOLDER = "{{last_frame}}"
# The upscale workflow's LoadVideo file: the trial clip to upscale.
VIDEO_PLACEHOLDER = "{{video}}"
# Scene prompts start with one of these: a cut starts fresh, a continue chains.
CUT_TAG = "[CUT]"
CONTINUE_TAG = "[CONTINUE]"
POLL_INTERVAL_SECONDS = 3.0
# A task's clips and job file go to output/MoneyPrinterTurbo/<task id>/ in ComfyUI.
OUTPUT_FOLDER = "MoneyPrinterTurbo"
JOB_FILE_NAME = "MoneyPrinterTurbo_job.json"
# A trial clip is about 290x512 at 9:16: enough to judge a job before the full render.
TRIAL_MEGAPIXELS = 0.15
VIDEO_EXTENSIONS = (".mp4", ".webm", ".mov", ".mkv")


class ComfyUIError(RuntimeError):
    """ComfyUI is unreachable, misconfigured or a job outlived the timeout."""


def is_enabled(settings: dict | None = None) -> bool:
    settings = config.app if settings is None else settings
    return bool(str(settings.get("comfyui_workflow_path", "") or "").strip())


def _base_url() -> str:
    return (
        str(config.app.get("comfyui_base_url", "") or "").strip().rstrip("/")
        or DEFAULT_BASE_URL
    )


def _timeout_seconds() -> float:
    try:
        return float(config.app.get("comfyui_timeout", DEFAULT_TIMEOUT_SECONDS))
    except (TypeError, ValueError):
        return DEFAULT_TIMEOUT_SECONDS


def _fill_placeholder(node: Any, placeholder: str, value: str) -> Any:
    # Substituting in the parsed tree keeps quotes in the prompt from breaking the JSON.
    if isinstance(node, dict):
        return {key: _fill_placeholder(item, placeholder, value) for key, item in node.items()}
    if isinstance(node, list):
        return [_fill_placeholder(item, placeholder, value) for item in node]
    if isinstance(node, str):
        return node.replace(placeholder, value)
    return node


def _fill_prompt(node: Any, prompt: str) -> Any:
    return _fill_placeholder(node, PROMPT_PLACEHOLDER, prompt)


def _drop_placeholder_nodes(workflow: dict, placeholder: str) -> dict:
    dropped = {
        node_id for node_id, node in workflow.items()
        if placeholder in json.dumps(node.get("inputs", {}))
    }
    if not dropped:
        return workflow
    # Links are [node_id, output_index]; the image input they feed must be optional.
    return {
        node_id: {**node, "inputs": {
            key: value for key, value in node.get("inputs", {}).items()
            if not (isinstance(value, list) and value and value[0] in dropped)
        }}
        for node_id, node in workflow.items() if node_id not in dropped
    }


def job_folder(task_id: str) -> str:
    return f"{OUTPUT_FOLDER}/{task_id}"


def clip_name(job_id: str, number: int, total: int, *, trial: bool = False) -> str:
    """The save prefix for shot ``number`` of ``total``. ComfyUI appends its own _00001_
    counter, so a redone shot lands next to the first try instead of replacing it; a trial
    clip is prefixed so the full render beside it is told apart."""
    kind = "trial_" if trial else ""
    return f"{job_folder(job_id)}/{OUTPUT_FOLDER}_{kind}{number:02d}of{total:02d}"


def _name_output(workflow: dict, save_as: str) -> None:
    for node in workflow.values():
        inputs = node.get("inputs", {})
        if isinstance(inputs.get("filename_prefix"), str):
            inputs["filename_prefix"] = save_as


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _lower_resolution(workflow: dict) -> bool:
    """Cap the workflow's output size at TRIAL_MEGAPIXELS; False if it has no size to lower.

    shortcut: lowers ``megapixels`` inputs and literal width/height pairs, which also
    catches an upscale node's size; name the size node if a workflow needs that kept.
    """
    lowered = False
    for node in workflow.values():
        inputs = node.get("inputs", {})
        if _is_number(inputs.get("megapixels")):
            inputs["megapixels"] = min(inputs["megapixels"], TRIAL_MEGAPIXELS)
            lowered = True
        width, height = inputs.get("width"), inputs.get("height")
        if _is_number(width) and _is_number(height) and width > 0 and height > 0:
            scale = min(1.0, (TRIAL_MEGAPIXELS * 1_000_000 / (width * height)) ** 0.5)
            # Video models want sizes in steps of 32.
            inputs["width"] = max(32, int(width * scale) // 32 * 32)
            inputs["height"] = max(32, int(height * scale) // 32 * 32)
            lowered = True
    return lowered


def _save_to_job_folder(job_id: str, name: str, data, mime: str, what: str, timeout: int) -> None:
    """Upload a file into the job's folder in ComfyUI's output. Never fails the task."""
    try:
        response = requests.post(
            f"{_base_url()}/upload/image",
            files={"image": (name, data, mime)},
            data={"type": "output", "subfolder": job_folder(job_id), "overwrite": "true"},
            timeout=timeout,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        logger.warning(f"could not save the {what} to ComfyUI's output: {exc}")


def save_job_file(task_id: str, payload: dict) -> None:
    """Put the job file next to the task's clips in ComfyUI's output."""
    data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    _save_to_job_folder(task_id, JOB_FILE_NAME, data, "application/json", "job file", 30)


def final_video_name(index: int = 1, *, trial: bool = False) -> str:
    kind = "trial_" if trial else ""
    return f"{OUTPUT_FOLDER}_{kind}final-{index}.mp4"


def save_final_video(job_id: str, video_path: str, index: int = 1, *, trial: bool = False) -> None:
    """Put the finished video next to its clips and job file, where the user looks for it.
    The task folder keeps its own copy for the WebUI."""
    try:
        with open(video_path, "rb") as video:
            _save_to_job_folder(job_id, final_video_name(index, trial=trial), video,
                                "video/mp4", "final video", 300)
    except OSError as exc:
        logger.warning(f"could not read the final video to copy it to ComfyUI: {exc}")


def split_shot(prompt: str) -> tuple[bool, str]:
    """Return (continues the previous shot, prompt without its tag).

    Untagged prompts (keyword fallback) continue, as chaining did before tags.
    """
    text = prompt.strip()
    for tag, continues in ((CUT_TAG, False), (CONTINUE_TAG, True)):
        if text.upper().startswith(tag):
            return continues, text[len(tag):].strip()
    return True, text


def _wrap(draw, text: str, font, width: int) -> list[str]:
    # Breaks at spaces; a word too wide for a line (CJK runs, long compounds) breaks by character.
    def fits(candidate: str) -> bool:
        return draw.textlength(candidate, font=font) <= width

    lines, line = [], ""
    for word in text.split():
        candidate = f"{line} {word}" if line else word
        if fits(candidate):
            line = candidate
            continue
        if line:
            lines.append(line)
        line = ""
        for char in word:
            if line and not fits(line + char):
                lines.append(line)
                line = ""
            line += char
    return lines + [line] if line else lines


def draft_card(
    path: str, *, index: int, total: int, prompt: str, size: tuple[int, int], font_path: str
) -> str:
    """Draw a placeholder card for one shot of a draft render; returns ``path``."""
    from PIL import Image, ImageDraw, ImageFont

    continues, text = split_shot(prompt)
    width, height = size
    image = Image.new("RGB", size, (24, 40, 64) if continues else (88, 28, 36))
    draw = ImageDraw.Draw(image)
    margin = width // 12
    header_font = ImageFont.truetype(font_path, width // 14)
    body_font = ImageFont.truetype(font_path, width // 24)
    header = f"Shot {index}/{total} · {'CONTINUE' if continues else 'CUT'}"
    draw.text((margin, margin), header, font=header_font, fill=(255, 255, 255))
    line_height = int(body_font.size * 1.4)
    y = margin + header_font.size * 2
    for line in _wrap(draw, text, body_font, width - 2 * margin):
        if y + line_height > height - margin:
            draw.text((margin, y), "…", font=body_font, fill=(220, 220, 220))
            break
        draw.text((margin, y), line, font=body_font, fill=(220, 220, 220))
        y += line_height
    image.save(path)
    return path


def _workflow_has(placeholder: str) -> bool:
    path = str(config.app.get("comfyui_workflow_path", "") or "").strip()
    try:
        with open(path, encoding="utf-8") as file:
            return placeholder in file.read()
    except OSError:
        return False


def uses_first_frame() -> bool:
    return _workflow_has(FIRST_FRAME_PLACEHOLDER)


def uses_last_frame() -> bool:
    return _workflow_has(LAST_FRAME_PLACEHOLDER)


def extract_last_frame(video_path: str) -> str:
    """Write the clip's last frame to a PNG beside it; "" if ffmpeg fails."""
    frame_path = f"{os.path.splitext(video_path)[0]}.last.png"
    try:
        # -update 1 keeps overwriting one image, so the file ends on the final frame.
        subprocess.run(
            [utils.get_ffmpeg_binary(), "-nostdin", "-v", "error", "-y",
             "-sseof", "-1", "-i", video_path, "-update", "1", frame_path],
            check=True, capture_output=True, timeout=120,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning(f"cannot extract last frame of {video_path}: {exc}")
        return ""
    return frame_path if os.path.isfile(frame_path) else ""


def _upload_image(root: str, image_path: str, *, what: str = "first frame",
                  suffix: str = ".png", mime: str = "image/png") -> str:
    name = f"mpt_{uuid.uuid4().hex}{suffix}"
    try:
        with open(image_path, "rb") as file:
            response = requests.post(
                f"{root}/upload/image",
                files={"image": (name, file, mime)},
                timeout=300,
            )
    except (OSError, requests.RequestException) as exc:
        raise ComfyUIError(f"cannot upload {what} to ComfyUI at {root}: {exc}") from exc
    if response.status_code != 200:
        raise ComfyUIError(
            f"ComfyUI rejected the {what} upload (HTTP {response.status_code}): "
            f"{response.text[:500]}"
        )
    result = response.json() or {}
    subfolder = str(result.get("subfolder") or "")
    return f"{subfolder}/{result['name']}" if subfolder else str(result.get("name") or name)


def _read_workflow(key: str) -> tuple[dict, str]:
    """The API-format workflow at config ``key``, and its raw text."""
    path = str(config.app.get(key, "") or "").strip()
    if not path:
        raise ComfyUIError(f"{key} is not set")
    try:
        with open(path, encoding="utf-8") as file:
            text = file.read()
        workflow = json.loads(text)
    except (OSError, ValueError) as exc:
        raise ComfyUIError(f"cannot read ComfyUI workflow {path}: {exc}") from exc
    if not isinstance(workflow, dict) or "nodes" in workflow or not all(
        isinstance(node, dict) and "class_type" in node for node in workflow.values()
    ):
        raise ComfyUIError(
            "ComfyUI workflow must be exported with 'Export (API)', "
            "not the regular 'Save' format"
        )
    return workflow, text


def load_workflow(
    prompt: str, first_frame_name: str = "", last_frame_name: str = "", *,
    save_as: str = "", trial: bool = False,
) -> dict:
    workflow, text = _read_workflow("comfyui_workflow_path")
    if PROMPT_PLACEHOLDER not in text:
        raise ComfyUIError(
            f"ComfyUI workflow has no {PROMPT_PLACEHOLDER} placeholder; put it "
            "in the prompt text of your text-to-video node"
        )
    workflow = _fill_prompt(workflow, prompt)
    for placeholder, name in (
        (FIRST_FRAME_PLACEHOLDER, first_frame_name), (LAST_FRAME_PLACEHOLDER, last_frame_name),
    ):
        workflow = (
            _fill_placeholder(workflow, placeholder, name) if name
            else _drop_placeholder_nodes(workflow, placeholder)
        )
    if save_as:
        _name_output(workflow, save_as)
    if trial and not _lower_resolution(workflow):
        logger.warning("trial: the ComfyUI workflow has no megapixels or width/height to lower")
    return workflow


def _find_video_url(root: str, prompt_id: str, outputs: Any) -> str:
    # VHS_VideoCombine reports videos under "gifs", core SaveVideo under "images".
    for node_output in (outputs or {}).values():
        for files in (node_output or {}).values():
            for file in files if isinstance(files, list) else []:
                if not isinstance(file, dict):
                    continue
                filename = str(file.get("filename") or "")
                # A LoadVideo node lists its input file too; only a saved video is the result.
                if file.get("type", "output") != "output":
                    continue
                if filename.lower().endswith(VIDEO_EXTENSIONS):
                    query = urlencode({
                        "filename": filename,
                        "subfolder": file.get("subfolder") or "",
                        "type": file.get("type") or "output",
                        # Ignored by ComfyUI; keeps the download cache key unique
                        # if ComfyUI ever reuses a filename.
                        "prompt_id": prompt_id,
                    })
                    return f"{root}/view?{query}"
    return ""


def generate_video(
    prompt: str, first_frame: str = "", last_frame: str = "", *,
    save_as: str = "", trial: bool = False,
) -> str:
    """Run the workflow for one prompt and return the ``/view`` URL of its video.

    Returns "" when ComfyUI ran the job but it failed or produced no video, so
    the caller can move on to the next scene. Raises :class:`ComfyUIError` when
    ComfyUI is unreachable, rejects the workflow, or the job outlives the
    timeout: every later scene would fail the same way.
    """
    root = _base_url()
    if last_frame and not uses_last_frame():
        raise ComfyUIError(
            f"ComfyUI workflow has no {LAST_FRAME_PLACEHOLDER} placeholder; add a "
            "LoadImage node set to it, wired to the video node's last-frame input"
        )
    first_frame_name = (
        _upload_image(root, first_frame) if first_frame and uses_first_frame() else ""
    )
    last_frame_name = _upload_image(root, last_frame) if last_frame else ""
    workflow = load_workflow(
        prompt, first_frame_name, last_frame_name, save_as=save_as, trial=trial
    )
    return _run(root, workflow, f"prompt={prompt!r}")


def upscale_enabled() -> bool:
    return bool(str(config.app.get("comfyui_upscale_workflow_path", "") or "").strip())


def upscale_video(video_path: str, *, save_as: str = "") -> str:
    """Upscale a trial clip with the upscale workflow; same returns and raises as
    :func:`generate_video`. Another render at full size starts from unrelated noise and
    looks nothing like the trial, so a full render upscales the trial's clips instead."""
    workflow, text = _read_workflow("comfyui_upscale_workflow_path")
    if VIDEO_PLACEHOLDER not in text:
        raise ComfyUIError(
            f"ComfyUI upscale workflow has no {VIDEO_PLACEHOLDER} placeholder; put it "
            "in the file of its Load Video node"
        )
    root = _base_url()
    name = _upload_image(root, video_path, what="trial clip", suffix=".mp4", mime="video/mp4")
    workflow = _fill_placeholder(workflow, VIDEO_PLACEHOLDER, name)
    if save_as:
        _name_output(workflow, save_as)
    return _run(root, workflow, f"upscale={os.path.basename(video_path)}")


def _run(root: str, workflow: dict, label: str) -> str:
    """Queue ``workflow`` and wait for it; the ``/view`` URL of its video, "" if the job
    failed, :class:`ComfyUIError` if ComfyUI is unreachable or the job times out."""
    generation_progress.submitting("comfyui")
    try:
        response = requests.post(
            f"{root}/prompt",
            json={"prompt": workflow, "client_id": uuid.uuid4().hex},
            timeout=30,
        )
    except requests.RequestException as exc:
        raise ComfyUIError(f"cannot reach ComfyUI at {root}: {exc}") from exc
    if response.status_code != 200:
        raise ComfyUIError(
            f"ComfyUI rejected the workflow (HTTP {response.status_code}): "
            f"{response.text[:1000]}"
        )
    prompt_id = str((response.json() or {}).get("prompt_id") or "")
    if not prompt_id:
        raise ComfyUIError("ComfyUI accepted the workflow without a prompt_id")
    logger.info(f"comfyui job queued: prompt_id={prompt_id}, {label}")

    deadline = time.monotonic() + _timeout_seconds()
    while time.monotonic() < deadline:
        time.sleep(POLL_INTERVAL_SECONDS)
        try:
            history = requests.get(f"{root}/history/{prompt_id}", timeout=30).json()
        except (requests.RequestException, ValueError) as exc:
            logger.warning(f"comfyui history poll failed, retrying: {exc}")
            continue
        entry = history.get(prompt_id) if isinstance(history, dict) else None
        if not entry:
            generation_progress.remote("comfyui", prompt_id, "running")
            continue
        status = entry.get("status") or {}
        if status.get("status_str") == "error":
            logger.error(
                f"comfyui job failed: prompt_id={prompt_id}, "
                f"messages={status.get('messages')}"
            )
            return ""
        if not status.get("completed", True):
            continue
        generation_progress.remote("comfyui", prompt_id, "succeeded")
        video_url = _find_video_url(root, prompt_id, entry.get("outputs"))
        if not video_url:
            logger.error(
                f"comfyui job finished without a video output: prompt_id={prompt_id}"
            )
        return video_url
    raise ComfyUIError(
        f"ComfyUI job {prompt_id} did not finish within "
        f"{_timeout_seconds():.0f}s; raise comfyui_timeout for slow workflows"
    )
