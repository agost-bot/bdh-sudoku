#!/usr/bin/env bash
# Install the packages of the lock file, and after that this package.
# The first command installs only files with a hash in the lock file. It also installs the locked
# pip. The second command builds this package with the locked setuptools. It installs no other
# package.
set -euo pipefail

# pip must use only the package indexes in the lock file. Thus it reads no config file, and
# --isolated makes it ignore its environment variables.
export PIP_CONFIG_FILE=/dev/null

# pip keeps no downloaded file. The exception: BDH_PACKAGE_FILES names a folder for the package
# files of the lock file. The test job of GitHub names one and keeps it between its runs. If
# the folder is not there, pip downloads the files into it. Then pip installs from the folder
# and asks no package index. pip compares each file with its hash in the lock file, also a
# file of the folder.
# The download goes to a folder with `.part` at the end of its name first. Thus a folder with
# the name of BDH_PACKAGE_FILES has each file of the lock file that made it. The script does
# not look if this is the lock file of today: with a folder of another lock file, the install
# stops.
first=(python -m pip --isolated install --no-cache-dir)
if [[ -n "${BDH_PACKAGE_FILES:-}" ]]; then
  if [[ ! -d "$BDH_PACKAGE_FILES" ]]; then
    python -m pip --isolated download --no-cache-dir --require-hashes \
      --requirement requirements.lock --dest "$BDH_PACKAGE_FILES.part"
    mv "$BDH_PACKAGE_FILES.part" "$BDH_PACKAGE_FILES"
  fi
  first+=(--no-index --find-links "$BDH_PACKAGE_FILES")
fi

"${first[@]}" --require-hashes --requirement requirements.lock
python -m pip --isolated install --no-cache-dir --no-deps --no-build-isolation --editable .
