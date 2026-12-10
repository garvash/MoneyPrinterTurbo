"""Continuous-story storyboard for the ComfyUI source.

A plan is ``{"motions": [str], "shots": [{"take": int, "event": str}]}``: each
take (a run of shots with the same ``take``) has one motion line, and each shot
one event happening around the moving subject. The first shot of a take is a
cut; the rest continue from the previous clip's last frame.
"""

from app.services import comfyui

NO_MUSIC = "Ambient sound only, no music."


def compose_prompts(plan: dict) -> list[str]:
    prompts = []
    previous_take = None
    for shot in plan["shots"]:
        take = shot["take"]
        tag = comfyui.CONTINUE_TAG if take == previous_take else comfyui.CUT_TAG
        prompts.append(f"{tag} {shot['event']} {plan['motions'][take]} {NO_MUSIC}")
        previous_take = take
    return prompts


def take_end(plan: dict, index: int) -> int:
    """The exclusive index where the take holding shot ``index`` ends."""
    shots = plan["shots"]
    end = index + 1
    while end < len(shots) and shots[end]["take"] == shots[index]["take"]:
        end += 1
    return end
