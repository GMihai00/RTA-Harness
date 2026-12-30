import re
import sys
import tomllib
from pathlib import Path


path = Path("pyproject.toml")
source = path.read_text(encoding="utf-8")
version = tomllib.loads(source)["project"]["version"]
if len(sys.argv) == 1:
    print(version)
    sys.exit(0)

part = sys.argv[1]
if part not in ("major", "minor", "patch") or not re.fullmatch(r"\d+\.\d+\.\d+", version):
    sys.exit(f"Cannot apply {part!r} bump to version {version!r}")

parts = [int(value) for value in version.split(".")]
index = ("major", "minor", "patch").index(part)
parts[index] += 1
parts[index + 1 :] = [0] * (2 - index)
new_version = ".".join(map(str, parts))

project = re.search(r"(?ms)^\[project\][^\n]*\n(?P<body>.*?)(?=^\[|\Z)", source)
if project is None:
    sys.exit("Missing [project] section in pyproject.toml")
start, end = project.span("body")
body, count = re.subn(
    r'(?m)^(\s*version\s*=\s*)(["\'])' + re.escape(version) + r"\2",
    lambda match: f"{match[1]}{match[2]}{new_version}{match[2]}",
    source[start:end],
)
if count != 1:
    sys.exit("Expected exactly one [project].version line in pyproject.toml")
path.write_text(source[:start] + body + source[end:], encoding="utf-8")
print(new_version)
