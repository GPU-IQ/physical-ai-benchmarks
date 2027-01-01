import re
from pathlib import Path


def reserve(root: Path, run_id: str, dry=False):
    if (
        not root.is_absolute()
        or ".." in root.parts
        or not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,95}", run_id)
    ):
        raise ValueError("absolute external root and simple ID required")
    for p in (root, *root.parents):
        if (
            p.is_symlink()
            or getattr(p, "is_junction", lambda: False)()
            or (p / ".git").exists()
            or (p / "src/gpuiq_bench").exists()
        ):
            raise ValueError("repository or linked destination")
    root = root.resolve(strict=True)
    dest = root / run_id
    if not dry:
        dest.mkdir(mode=0o700)
    elif dest.exists():
        raise FileExistsError(run_id)
    return dest
