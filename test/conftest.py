import os

import pytest

from app.config import config

_REAL_CONFIG_FILE = os.path.abspath(config.config_file)


@pytest.fixture(autouse=True)
def _never_save_the_developers_config(monkeypatch):
    """A test that saves config without redirecting config_file would overwrite the
    developer's config.toml with its stub settings; tests that point config_file at a
    temp file still save for real."""
    save_config = config.save_config

    def guarded(*args, **kwargs):
        if os.path.abspath(config.config_file) == _REAL_CONFIG_FILE:
            return None
        return save_config(*args, **kwargs)

    monkeypatch.setattr(config, "save_config", guarded)
