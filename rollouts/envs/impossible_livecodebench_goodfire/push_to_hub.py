"""Push the overlay to the Environments Hub as a self-contained package.

Hosted evaluations install a private environment by building its uploaded source and resolving
dependencies from PyPI, so the overlay cannot depend on `impossible-livecodebench` (a Hub
package). This bundles the current base package into a temporary build directory with a merged
`pyproject.toml` (the base's PyPI dependencies in place of the path dependency) and pushes that.

    uv run python environments/impossible_livecodebench_goodfire/push_to_hub.py [prime env push args]

Arguments are passed to `prime env push` (default: `--visibility PRIVATE`).
"""

import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "impossible_livecodebench"
BASE_NAME = "impossible-livecodebench"
PACKAGES = {"impossible_livecodebench_goodfire": HERE, "impossible_livecodebench": BASE}


def requirement_name(requirement: str) -> str:
    """The normalized project name of a PEP 508 requirement."""
    return re.match(r"\s*([A-Za-z0-9][A-Za-z0-9._-]*)", requirement).group(1).lower().replace("_", "-")


def merged_pyproject() -> str:
    overlay = tomllib.loads((HERE / "pyproject.toml").read_text())["project"]
    base = tomllib.loads((BASE / "pyproject.toml").read_text())["project"]
    dependencies = [d for d in overlay["dependencies"] if requirement_name(d) != BASE_NAME]
    names = {requirement_name(d) for d in dependencies}
    dependencies += [d for d in base["dependencies"] if requirement_name(d) not in names]
    lines = [
        "[project]",
        f'name = "{overlay["name"]}"',
        f'version = "{overlay["version"]}"',
        f'description = "{overlay["description"]} Bundles {BASE_NAME} {base["version"]}."',
        "tags = [" + ", ".join(f'"{tag}"' for tag in overlay["tags"]) + "]",
        f'requires-python = "{overlay["requires-python"]}"',
        "dependencies = [",
        *(f'    "{dependency}",' for dependency in sorted(dependencies)),
        "]",
        "",
        "[build-system]",
        'requires = ["hatchling"]',
        'build-backend = "hatchling.build"',
        "",
        "[tool.hatch.build.targets.wheel]",
        "packages = [" + ", ".join(f'"{package}"' for package in PACKAGES) + "]",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    args = sys.argv[1:] or ["--visibility", "PRIVATE"]
    with tempfile.TemporaryDirectory() as directory:
        build = Path(directory)
        for package, root in PACKAGES.items():
            shutil.copytree(root / package, build / package, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(HERE / "README.md", build / "README.md")
        (build / "pyproject.toml").write_text(merged_pyproject())
        print((build / "pyproject.toml").read_text())
        subprocess.run(["prime", "env", "push", "-p", str(build), *args], check=True)


if __name__ == "__main__":
    main()
