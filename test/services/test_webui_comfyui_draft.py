import ast
import json
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent.parent
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"
HELPERS = {"_restored_scene_prompts_state", "_pinned_scene_prompts", "_draft_scene_prompts_state",
           "_storyboard_refresh_seconds"}


def _load_helpers():
    # Importing Main.py renders the whole page; compile only the pure helpers.
    tree = ast.parse(WEBUI_MAIN.read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in HELPERS]
    namespace = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(WEBUI_MAIN), "exec"), namespace)
    return namespace


HELPERS_NS = _load_helpers()
restored_state = HELPERS_NS["_restored_scene_prompts_state"]
pinned = HELPERS_NS["_pinned_scene_prompts"]


def test_restored_scene_prompts_apply_only_while_the_script_is_unchanged():
    stored = restored_state({"video_script": "s", "scene_prompts": ["[CUT] a"], "draft": True})
    assert pinned(stored, "s") == ["[CUT] a"]
    assert pinned(stored, "s edited") is None


def test_tasks_without_scene_prompts_pin_nothing():
    assert restored_state({"video_script": "s", "scene_prompts": None}) is None
    assert restored_state({"video_script": "s", "scene_prompts": []}) is None
    assert pinned(None, "s") is None


def test_every_locale_translates_the_draft_strings():
    for path in (ROOT_DIR / "webui" / "i18n").glob("*.json"):
        translation = json.loads(path.read_text(encoding="utf-8"))["Translation"]
        assert translation.get("Draft (placeholder cards)"), path.name
        assert translation.get("Draft Help"), path.name


def test_a_finished_draft_pins_its_shots_for_the_next_generate():
    draft_state = HELPERS_NS["_draft_scene_prompts_state"]
    stored = draft_state({"script": "s", "params": {"video_script": "", "scene_prompts": ["[CUT] a"]}})
    assert pinned(stored, "s") == ["[CUT] a"]
    assert draft_state({}) is None
    assert draft_state({"script": "s", "params": {"scene_prompts": None}}) is None


STORYBOARD_KEYS = (
    "Continuous Story", "Continuous Story Help", "Storyboard", "Storyboard Motion Line",
    "Storyboard Redo", "Storyboard Redo From Here", "Storyboard Rebuild",
    "Storyboard Save Event", "Storyboard Shot Missing", "Storyboard Needs Last Frame",
    "Storyboard Busy",
)


def test_every_locale_translates_the_storyboard_strings():
    for path in (ROOT_DIR / "webui" / "i18n").glob("*.json"):
        translation = json.loads(path.read_text(encoding="utf-8"))["Translation"]
        for key in STORYBOARD_KEYS:
            assert translation.get(key), f"{path.name}: {key}"


def test_restored_state_carries_the_story_plan():
    plan = {"motions": ["M"], "shots": [{"take": 0, "event": "a"}]}
    stored = restored_state({"video_script": "s", "scene_prompts": ["[CUT] a"], "story_plan": plan})
    assert stored["plan"] == plan
    assert pinned(stored, "s") == ["[CUT] a"]
    assert restored_state({"video_script": "s", "scene_prompts": ["[CUT] a"]})["plan"] is None


def test_storyboard_polls_only_while_an_action_runs():
    # Every refresh re-sends each shot's clip, so an idle dialog must not poll.
    refresh = HELPERS_NS["_storyboard_refresh_seconds"]
    assert refresh(True) == 2
    assert refresh(False) is None
