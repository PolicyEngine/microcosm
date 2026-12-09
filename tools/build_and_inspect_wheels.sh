#!/usr/bin/env bash

set -euo pipefail

readonly packages_dir="${1:-packages}"
readonly wheel_dir="${2:-dist}"

shopt -s nullglob
shards=("${packages_dir}"/*/)
if ((${#shards[@]} == 0)); then
  echo "::error::No package shards found under ${packages_dir}/"
  exit 1
fi

mkdir -p "${wheel_dir}"
existing_wheels=("${wheel_dir}"/*.whl)
if ((${#existing_wheels[@]} != 0)); then
  echo "::error::Wheel output directory is not empty: ${wheel_dir}/"
  exit 1
fi

for shard in "${shards[@]}"; do
  uv build --wheel "${shard}" --out-dir "${wheel_dir}"
done

for shard in "${shards[@]}"; do
  distribution=$(basename "${shard%/}")
  normalized_distribution=${distribution//-/_}
  wheels=("${wheel_dir}/${normalized_distribution}"-*.whl)
  if ((${#wheels[@]} != 1)); then
    echo "::error::Expected one wheel for ${distribution}; found ${#wheels[@]}"
    exit 1
  fi

  uvx --from check-wheel-contents==0.6.3 check-wheel-contents \
    --no-config \
    --src-dir "${shard}src" \
    "${wheels[0]}"

  # check-wheel-contents compares only the library tree, never .dist-info.
  # Require each file pyproject.toml's license-files declares, byte for byte,
  # under <dist-info>/licenses/ and nothing else there. hatchling silently
  # drops a pattern that matches no file, so refuse that here.
  uv run --no-project python - "${shard}" "${wheels[0]}" <<'PY'
import glob, os, sys, tomllib, zipfile

shard, wheel = sys.argv[1:]
with open(os.path.join(shard, "pyproject.toml"), "rb") as f:
    patterns = tomllib.load(f)["project"].get("license-files", [])
expected = {}
for pattern in patterns:
    # A PEP 639 pattern's ** spans any number of directories.
    matches = glob.glob(os.path.join(shard, pattern), recursive=True)
    paths = [p for p in matches if os.path.isfile(p)]
    if not paths:
        print(f"::error::{shard}: license-files pattern {pattern!r} matches no file")
        sys.exit(1)
    for path in paths:
        expected[os.path.relpath(path, shard).replace(os.sep, "/")] = path
name, version = os.path.basename(wheel).split("-")[:2]
prefix = f"{name}-{version}.dist-info/licenses/"
with zipfile.ZipFile(wheel) as archive:
    found = {n.removeprefix(prefix) for n in archive.namelist() if n.startswith(prefix)}
    if found != expected.keys():
        print(f"::error::{wheel}: licence files {sorted(found)}, declared {sorted(expected)}")
        sys.exit(1)
    for relative, path in sorted(expected.items()):
        with open(path, "rb") as f:
            if archive.read(prefix + relative) != f.read():
                print(f"::error::{wheel}: {prefix}{relative} differs from {path}")
                sys.exit(1)
print(f"{os.path.basename(wheel)}: {len(expected)} declared licence file(s) match source")
PY
done

built_wheels=("${wheel_dir}"/*.whl)
if ((${#built_wheels[@]} != ${#shards[@]})); then
  echo "::error::Expected ${#shards[@]} wheels; found ${#built_wheels[@]}"
  exit 1
fi

printf 'Built and inspected %d wheels:\n' "${#built_wheels[@]}"
printf '  %s\n' "${built_wheels[@]}"
