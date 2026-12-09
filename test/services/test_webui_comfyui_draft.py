import ast
import json
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent.parent
WEBUI_MAIN = ROOT_DIR / "webui" / "Main.py"
HELPERS = {"_restored_scene_prompts_state", "_pinned_scene_prompts", "_draft_scene_prompts_state"}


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
