#!/usr/bin/env bash
# Make requirements.lock from requirements.in in the dev container. If a version in the lock file
# agrees with requirements.in, uv keeps this version. The lock file permits only wheels.
set -euo pipefail

# Use only the package indexes in this script, and no package settings of the user or the system.
unset "${!PIP_@}" "${!UV_@}"
export PIP_CONFIG_FILE=/dev/null

# The project does not need uv. Thus this script installs uv in a temporary virtual environment.
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python -m venv "$tmp/venv"
echo "uv==0.13.10 --hash=sha256:7cc9c41b43d583e34c781fd3446405b06e9c5fa2db468ce2a534d353db6429e5" \
  > "$tmp/uv.txt"
"$tmp/venv/bin/python" -m pip --isolated install --quiet --disable-pip-version-check \
  --index-url https://pypi.org/simple --require-hashes --requirement "$tmp/uv.txt"

"$tmp/venv/bin/uv" --no-config pip compile \
  --python "$(command -v python)" \
  --default-index https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cu134 \
  --index-strategy unsafe-best-match \
  --only-binary :all: \
  --generate-hashes \
  --emit-index-url \
  --emit-build-options \
  --custom-compile-command "bash .devcontainer/lock.sh" \
  --output-file requirements.lock \
  requirements.in
