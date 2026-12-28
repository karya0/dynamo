#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# usage: run.sh <test sha> <new label> [driver.py options]
# Checks out the test commit in guard-e2e/dynamo, rebuilds dynamo._core if Rust sources differ from
# the last release build, runs driver.py, and records which code ran.
S=/images/kapila/dram-guard-pr-20261223
. $S/guard-e2e/env.sh
K=$S/k3b-725926f3/kvcr
L=$E/logs/$2
D=$E/dynamo
SHA=$1
free() { df --output=avail -BG /images | tail -1 | tr -dc 0-9; }
[ "$(free)" -ge 60 ] || { echo "STOP: less than 60G free"; exit 1; }
mkdir "$L" || exit 1
shift 2
export UV_CACHE_DIR=$E/uv-cache PIP_CACHE_DIR=$E/pip-cache VIRTUAL_ENV=$E/venv PATH=$E/venv/bin:$PATH
export PYTHONDONTWRITEBYTECODE=1 UCX_NET_DEVICES=eno8303
[ -z "$(git -C $D status --short)" ] || { echo "STOP: checkout not clean"; exit 1; }
git -C $D fetch -q origin wip/guard-e2e-frontend || exit 1
git -C $D checkout -q --detach "$SHA" || exit 1
CORE=$D/lib/bindings/python/src/dynamo/_core.abi3.so
BUILT=$(cat $E/built-sha-release 2>/dev/null)
if [ ! -f $CORE ] || [ -z "$BUILT" ] || ! git -C $D diff --quiet "$BUILT" "$SHA" -- lib Cargo.toml Cargo.lock; then
  echo "building"
  (cd $D/lib/bindings/python && timeout 3000 maturin develop --uv --release </dev/null > $L/build.log 2>&1) || { tail -40 $L/build.log; exit 1; }
  echo "$SHA" > $E/built-sha-release
  [ "$(free)" -ge 60 ] || { echo "STOP: less than 60G free after the build"; exit 1; }
fi
prov() {
  echo "$1 $(date -u +%FT%TZ) dynamo $(git -C $D rev-parse HEAD) parent $(git -C $D rev-parse HEAD~1) dirty=[$(git -C $D status --short)] release build from $(cat $E/built-sha-release)"
  echo "$1 _core $(sha256sum $CORE | cut -c1-64) $(stat -c %y $CORE)"
  echo "$1 kvcr $(git -C $K rev-parse HEAD) dirty=[$(git -C $K status --short)]"
}
prov before | tee $L/provenance.txt
python -c "import dynamo.frontend as f, dynamo._core as c; print('imports', f.__file__, c.__file__)" | tee -a $L/provenance.txt
timeout -k 10 3000 python $D/tests/guard_e2e_frontend/driver.py --logs $L/run --kvcr-python $K/.venv/bin/python "$@" </dev/null > $L/driver.log 2>&1
echo "driver rc=$?" | tee -a $L/provenance.txt
prov after | tee -a $L/provenance.txt
find $L/run -path "*/pool/*" -type f -delete
echo "free $(free)G"
tail -c 6000 $L/driver.log
