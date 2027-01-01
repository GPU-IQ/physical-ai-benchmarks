"""Print byte inventory, never write to either checkout."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path


def record(data):
    return [len(data), hashlib.sha256(data).hexdigest()]


def inspect(root, baseline):
    def git(*args):
        return subprocess.check_output(["git", "--no-optional-locks", *args], cwd=root)

    revision = git("rev-parse", "HEAD").decode().strip()
    pin = baseline["revision"]
    tracked = set(git("ls-tree", "-r", "--name-only", revision, "results").decode().splitlines())
    actual = {
        p.relative_to(root).as_posix(): record(p.read_bytes())
        for p in root.glob("results/**/*")
        if p.is_file() and not p.is_symlink()
    }
    pinned = {
        p: record(git("show", pin + ":" + p))
        for p in git("ls-tree", "-r", "--name-only", pin, "results").decode().splitlines()
    }
    return dict(
        revision=revision,
        files=actual,
        untracked=sorted(actual.keys() - tracked),
        different=[p for p in pinned if pinned[p] != actual.get(p)],
        newer={
            p: actual.get(p)
            for p in tracked
            if p not in pinned or pinned[p] != record(git("show", revision + ":" + p))
        }
        if revision != pin
        else {},
        pinned_match=pinned == baseline["files"],
    )


if __name__ == "__main__":
    audit = json.loads((Path(__file__).resolve().parents[1] / "tests/audit.json").read_bytes())
    print(
        json.dumps(
            {
                name: inspect(Path(path), baseline) if path else "unavailable"
                for (name, baseline), path in zip(
                    audit.items(),
                    [sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None],
                    strict=True,
                )
            },
            indent=2,
        )
    )
