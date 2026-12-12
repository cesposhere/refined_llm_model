from pathlib import Path
from typing import Any, Dict
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = REPO_ROOT / "config.yaml"


def load_config(config_path: Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # Resolve all repo-relative paths to absolute Path objects
    for key, rel_path in cfg.get("paths", {}).items():
        cfg["paths"][key] = str((REPO_ROOT / rel_path).resolve())
    return cfg


CFG = load_config()