"""Copy `src/phobos_stream` into the ComfyUI bundle, without the modules no ComfyUI node can reach."""

from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "phobos_stream"
BUNDLE = ROOT / "ComfyUI-PhobosStream" / "phobos_stream"
# Standalone server, CLI, Diffusers/MLX pipelines and video export: unused by the nodes.
EXCLUDED = (
    "cli.py",
    "media/",
    "pipeline/stage_runner.py",
    "pipelines/",
    "server/",
    "streaming/mlx_block_streamer.py",
)


def bundle_files() -> list[str]:
    """Relative paths (POSIX) of every engine file the ComfyUI bundle must contain."""
    files = (p.relative_to(SRC).as_posix() for p in SRC.rglob("*") if p.is_file())
    return sorted(f for f in files if "__pycache__" not in f and not f.endswith(".DS_Store") and not f.startswith(EXCLUDED))


def main() -> None:
    """Make the bundle match `src` exactly (stale files are removed)."""
    shutil.rmtree(BUNDLE)
    for rel in bundle_files():
        (BUNDLE / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(SRC / rel, BUNDLE / rel)
    print(f"{len(bundle_files())} files -> {BUNDLE}")


if __name__ == "__main__":
    main()
