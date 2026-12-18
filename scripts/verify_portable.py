"""Stage the timing example in an empty directory and run it there. No publishing."""

from pathlib import Path
from tempfile import TemporaryDirectory
import os, subprocess, sys


FILES = (
    "WORKFLOW.md",
    "scripts/ensemble_timing.py",
    "scripts/reaper_media.py",
    "scripts/check_ensemble_timing.py",
    "scripts/verify_portable.py",
)


def main():
    root = Path(__file__).resolve().parent.parent
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name in FILES:
            src = root / name
            if src.is_symlink() or not src.is_file() or src.resolve() != src:
                raise ValueError(name)
            content = src.read_text(encoding="utf-8")
            if name != "scripts/verify_portable.py" and any(
                x in content
                for x in ("/Users/", "/home/", "PRIVATE KEY-----", "ghp_", "sk-proj-")
            ):
                raise ValueError("Review local identifiers in " + name)
            dst = folder / name
            dst.parent.mkdir(exist_ok=True)
            dst.write_text(content, encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
        subprocess.run(
            [sys.executable, "-E", "-s", "-B", "scripts/check_ensemble_timing.py"],
            check=True,
            cwd=folder,
            env=env,
        )
        if sorted(
            p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()
        ) != sorted(FILES):
            raise RuntimeError("Unexpected file in demo")
    print("Verified isolated timing example only. No files published.")


if __name__ == "__main__":
    main()
