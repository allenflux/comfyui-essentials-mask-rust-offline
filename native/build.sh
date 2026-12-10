#!/bin/sh
set -eu
if [ "$#" -ne 1 ]; then
    echo "usage: sh native/build.sh /path/to/_mask_ops.so" >&2
    exit 2
fi
test "$(uname -s)" = Linux
test "$(uname -m)" = x86_64
source=$(CDPATH= cd "$(dirname "$0")" && pwd)/mask_ops.rs
rustc --edition=2021 --crate-type=cdylib -C opt-level=3 -C strip=debuginfo "$source" -o "$1"
