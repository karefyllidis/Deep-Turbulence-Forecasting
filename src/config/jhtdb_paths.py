"""Resolve JHTDB data paths: repo-local laptop cache vs external-drive storage.

configs/jhtdb.yaml has a `storage: local|external` selector and two
path blocks (`local`, `external`). Scripts pass a --storage CLI flag to override the
config's selector per run (e.g. keep coarse data on the laptop, route high-resolution
fetches to an external drive) without editing the YAML.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "configs" / "jhtdb.yaml"


def _abs(path_str) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    return REPO_ROOT / p


def load_jhtdb_config(config_path: Path = None) -> dict:
    """Load configs/jhtdb.yaml as a plain dict (empty if missing/unreadable)."""
    if config_path:
        config_path = Path(config_path)
    else:
        config_path = DEFAULT_CONFIG
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path
    if not config_path.exists():
        return {}
    try:
        import yaml
    except ImportError:
        return {}
    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def resolve_jhtdb_paths(config_path: Path = None, storage_override: str = None) -> dict:
    """Resolve cutout_path/slices_dir/data_root for the active storage location.

    storage_override (e.g. a --storage CLI flag) takes precedence over the config's
    `storage` key (default "local"). Falls back to flat top-level cutout_path/slices_dir
    keys if the config predates the local/external blocks. Also returns the other
    top-level config keys (dataset, variable, t0, mt, x0/y0/z0, nx/ny/nz, ...) unchanged.
    """
    cfg = load_jhtdb_config(config_path)

    if storage_override:
        storage = storage_override
    else:
        storage = cfg.get("storage", "local")

    if storage in cfg:
        block = cfg[storage]
    else:
        block = cfg

    if block.get("cutout_path"):
        cutout_path = _abs(block["cutout_path"])
    elif block.get("out"):
        cutout_path = _abs(block["out"])
    else:
        cutout_path = _abs("data/raw/isotropic_cutout.h5")

    if cutout_path.name.endswith(".h5"):
        data_root = cutout_path.parent.parent
    else:
        data_root = cutout_path.parent

    if block.get("slices_dir"):
        slices_dir = _abs(block["slices_dir"])
    elif block.get("in"):
        slices_dir = _abs(block["in"])
    else:
        slices_dir = data_root / "raw" / "isotropic_2d"

    passthrough = {}
    for key, value in cfg.items():
        if key not in ("local", "external", "storage"):
            passthrough[key] = value

    result = {
        "storage": storage,
        "cutout_path": cutout_path,
        "slices_dir": slices_dir,
        "data_root": data_root,
    }
    result.update(passthrough)
    return result
