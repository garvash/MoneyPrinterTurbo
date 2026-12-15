"""The settings preset file: the WebUI's Export/Import Settings, and the job file a ComfyUI render
leaves next to its clips so the same job can be imported and run again."""

import os
from pathlib import Path

from app.services import bgm as bgm_service

# 设置预设与密钥备份使用各自的文件标识。导入时先校验 schema 和版本，
# 避免把任务记录、config.toml 或其它 JSON 误当成本功能的导出文件。
SETTINGS_PRESET_SCHEMA = "moneyprinterturbo.settings-preset"
SETTINGS_PRESET_VERSION = 1
# 预设只描述生成参数。素材、配音和配乐都是本机文件路径，预设通常要在另一台
# 机器或另一个容器里导入，带上这些路径只会指向不存在的文件。
PRESET_EXCLUDED_PARAM_KEYS = frozenset(
    {
        "video_materials",
        "custom_audio_file",
        "bgm_file",
    }
)


def _builtin_song_name(bgm_file: str) -> str:
    """The built-in song's file name if ``bgm_file`` names or points at one, else ""."""
    name = os.path.basename(str(bgm_file))
    try:
        builtin = bgm_service.resolve_builtin_bgm_file(name)
    except ValueError:
        return ""
    if str(bgm_file) == name or os.path.samefile(builtin, bgm_file):
        return name
    return ""


def build_settings_preset_payload(params, app_version):
    """构造生成参数预设文件内容。"""
    preset_params = {
        key: value
        for key, value in params.items()
        if key not in PRESET_EXCLUDED_PARAM_KEYS
    }
    bgm_file = params.get("bgm_file")
    if bgm_file and params.get("bgm_type") in ("preset", "random"):
        # 自定义文件属于本机资源，不能进入可移植的设置预设。只保留内置歌曲的文件名，
        # 避免导出文件包含绝对路径或另一台设备不存在的 UUID。A continuous story pins
        # its random pick, so a job file names that song for the rerun.
        try:
            song = _builtin_song_name(bgm_file)
        except OSError:
            song = ""
        if song:
            preset_params["bgm_type"] = "preset"
            preset_params["bgm_file"] = Path(song).name
    return {
        "schema": SETTINGS_PRESET_SCHEMA,
        "version": SETTINGS_PRESET_VERSION,
        "app_version": str(app_version),
        "params": preset_params,
    }
