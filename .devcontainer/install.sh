#!/usr/bin/env bash
# Install the packages of the lock file, and after that this package.
# The first command installs only files with a hash in the lock file. It also installs the locked
# pip. The second command builds this package with the locked setuptools. It installs no other
# package.
set -euo pipefail

# pip must use only the package indexes in the lock file. Thus it reads no config file, and
# --isolated makes it ignore its environment variables.
export PIP_CONFIG_FILE=/dev/null

python -m pip --isolated install --no-cache-dir --require-hashes --requirement requirements.lock
python -m pip --isolated install --no-cache-dir --no-deps --no-build-isolation --editable .
