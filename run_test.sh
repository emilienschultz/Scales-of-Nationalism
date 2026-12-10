#!/usr/bin/env bash
# Run the unit tests (pytest, in tests/).
#
#   ./run_test.sh                 every test (about 20 seconds)
#   ./run_test.sh --fast          skip the end-to-end pipeline tests (about 7 seconds)
#   ./run_test.sh -v              one line per test, with its name
#   ./run_test.sh -k silhouette   only the tests whose name contains "silhouette"
#   ./run_test.sh tests/test_k_selection.py     one file
#
# Any other argument is passed to pytest. Another interpreter can be chosen
# with PYTHON=/path/to/python ./run_test.sh
#
# A test reported as "xfailed" documents a known bug: see its reason in the
# summary printed at the end.

set -euo pipefail
cd "$(dirname "$0")"

args=()
for arg in "$@"; do
    if [ "$arg" = "--fast" ]; then
        args+=(-m "not slow")
    else
        args+=("$arg")
    fi
done

exec "${PYTHON:-python}" -m pytest ${args[@]+"${args[@]}"}
