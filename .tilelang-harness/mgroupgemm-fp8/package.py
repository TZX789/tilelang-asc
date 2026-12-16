"""Build an isolated manual-run archive from the code pytest actually imports."""
from pathlib import Path
import tarfile

project = Path(__file__).resolve().parent
root = project.parents[1]
operator = root / "examples/ascend/mgroupgemm"
runtime = project / "runtime"
dest = root / ".workspace" / project.name
dest.mkdir(parents=True, exist_ok=True)
out = dest / f"{project.name}.tar.gz"
nested = Path(".tilelang-harness") / project.name

with tarfile.open(out, "w:gz") as archive:
    def add(src, rel):
        archive.add(src, arcname=str(Path(project.name) / rel), recursive=False)

    for name in (
        "test_mgroupgemm.py", "test_mgroupgemm_baseline.py", "test_fp8_schedule.py",
        "test_fp8_performance.py", "build_heuristics.py",
    ):
        add(operator / name, name)
    for source in sorted((operator / "deepgemm").rglob("*")):
        if source.suffix in (".py", ".pyx"):
            add(source, source.relative_to(operator))
    add(project / "run.sh", "run.sh")
    for name in ("bench.py", "spec.json"):
        add(project / name, nested / name)
    for source in sorted((runtime / "python/tilelang_harness").rglob("*.py")):
        add(source, nested / "runtime" / source.relative_to(runtime))
    for name in ("adapter.py", "target.json", "hardware/peaks.json", "hardware/hardware.json"):
        path = Path("targets/ascend") / name
        add(runtime / path, nested / "runtime" / path)
print(out)
