uv run --no-sync microcosm-publish-release-build "$RUN/release/releases/microcosm-us-2024-local" \
  --repo-id policyengine/populace-us --artifact-root "$RUN/release" --preflight-only \
  > "$RUN/logs/preflight.log" 2>&1; echo "Preflight ended with $?"
