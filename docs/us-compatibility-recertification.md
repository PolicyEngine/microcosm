# US compatibility recertification

Microcosm no longer makes or publishes US compatibility recertifications.
policyengine.py's compatibility check replaces them.

## What a recertification was

A `compatibility_recertification` build was a new build of the US national
release, `microcosm-us-2024-national`, made from a published, certified
calibration build (its parent). It republished the parent's files byte for
byte, transformed no data, and added evidence measured under a newer
policyengine-us: a replay of the country loader, the stored columns the newer
engine read differently, and drift scores on the same H5 under both engines.
Its `compatible_model_packages` claim added the newer version, so
policyengine.py could certify the old data for the newer model without a
rebuild.

The tool that built and scored recertifications and the code that certified
them are gone. `microcosm.data.compatibility_recertification` keeps only the
release type, `is_recertification` and the refusal text
(`NO_LONGER_PUBLISHED`), so Microcosm can still recognise and refuse one:

- `microcosm-publish-release-build` refuses a recertification before any
  other check, with or without `--preflight-only` or `--make-current`, and
  names policyengine.py's check. The release contract refuses one too.
- `microcosm-promote-release-build` refuses to make a recertification its
  release's current build.

## What replaces it

policyengine.py's `scripts/bundle.py check-compatibility` checks one
published build against one newer model version and records a pass, which
policyengine.py's certification uses as the `compatibility_checked_exact_pair`
basis. Its `.github/workflows/check-model-compatibility.yaml` workflow runs the
check at 06:17 UTC on Tuesdays and Fridays: for each country whose newest
model release the bundle doesn't pin yet, it checks the builds the bundle
pins with that version and opens a draft certification pull request when
they pass. See policyengine.py's
[data certification guide](https://github.com/PolicyEngine/policyengine.py/blob/main/docs/engineering/skills/data-certification.md),
sections
["The compatibility check"](https://github.com/PolicyEngine/policyengine.py/blob/main/docs/engineering/skills/data-certification.md#the-compatibility-check)
and
["The scheduled workflow"](https://github.com/PolicyEngine/policyengine.py/blob/main/docs/engineering/skills/data-certification.md#the-scheduled-workflow).

## The published recertification

One recertification was published, on 2026-11-15:
`populace-us-2024-b5db384-recert-pe-us-2.90.4-r085672fa9`, of the build
`populace-us-2024-b5db384-8b0c1950b65f-20261024T083103Z` (see
[the US known issues](us-known-issues.md)). It stays listed in
`releases.json` and still loads by name, as any listed build does:

```python
import microcosm.data

dataset = microcosm.data.load(
    "us", build="populace-us-2024-b5db384-recert-pe-us-2.90.4-r085672fa9"
)
```

The loader checks the installed versions against the build's claims:
policyengine-us 2.2.1 or 2.90.4, and policyengine-core 3.32.5 or 3.33.3.
A load that names no build never chooses it, and promotion refuses to make
it current.
