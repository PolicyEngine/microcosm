"""The published-dataset registry: ``(country, year, variant) -> DatasetSpec``.

This is the single source of truth for what microcosm has published and where it
lives. Adding a dataset is one :class:`DatasetSpec` entry here plus its uploaded
artifact on the Hub — never a new package or repository. The loader
(:mod:`microcosm.data.loader`) reads this registry; nothing else hard-codes a
repo id, filename, or engine class.

A spec is deliberately data-only (no logic): it names the Hugging Face dataset
repo and file that hold the population, and the policyengine engine class that
reads it. The loader imports that engine lazily, so installing
``microcosm-data`` pulls neither torch nor any country engine until a load
actually needs one — country engines are optional extras (``microcosm-data[us]``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

__all__ = [
    "DEFAULT_VARIANT",
    "DatasetSpec",
    "REGISTRY",
    "register",
    "spec_for_release",
]

DEFAULT_VARIANT = "compact"


@dataclass(frozen=True)
class DatasetSpec:
    """One published microcosm population and how to read it.

    Attributes:
        country: ISO-style country slug (lowercase), e.g. ``"us"``. The first
            element of the registry key and the name of the install extra that
            provides the engine (``microcosm-data[<country>]``).
        year: The population year. The second element of the registry key.
        variant: Dataset scale/contract variant. ``"compact"`` is the default
            fast national microsimulation artifact; local-geography builds
            should use a separate variant such as ``"local"``.
        hf_repo: The Hugging Face **dataset** repo holding the artifact, e.g.
            ``"policyengine/populace-us"``.
        filename: The artifact filename within ``hf_repo``, e.g.
            ``"populace_us_2024.h5"``: the name a tagged build's manifest
            declares, and the file the repository's root held in the tagged
            layout, which the switch tool's ``delete-old-layout`` step
            deleted.
        build_folder_filename: The dataset file name new builds of
            ``release`` declare, when it differs from ``filename``: the US
            national release's builds declare ``microcosm_us_2024.h5``,
            while the builds the US switch moved into folders keep
            ``filename``. The loader accepts either for a listed build.
        engine_module: The importable module holding the dataset class, e.g.
            ``"policyengine_us.data"``.
        engine_class: The class in ``engine_module`` that reads the H5 and is
            accepted by ``Microsimulation(dataset=...)``, e.g.
            ``"USSingleYearDataset"``.
        engine_package: The pip package providing the engine, e.g.
            ``"policyengine-us"`` — named in the install extra and in the
            ImportError when the engine is absent.
        release: The release the loader reads through the repository's
            ``releases.json``, whose builds are in
            ``releases/<release>/<build>/``: one whose builds publish into
            their own folders, or ``populace-uk-2023``, whose one build the
            switch moved into a folder. The loader reads the release's
            current build there (or a listed build that ``build=`` pins) and
            loads ``filename`` from that build's folder.
        staged_bundle_repo: The Hugging Face dataset repository that
            receives staged bundles of this release's builds, each under
            ``staged/<run ID>/``: a build's files, inspectable without being
            published, since staging never writes ``releases/`` or
            ``releases.json``. ``microcosm-stage-release-build``, the UK
            build command and the UK re-stage command stage there unless
            told another repository, and ``tools/fetch_staged_bundle.py
            --release`` reads from it. For the US and UK releases it is the
            country's staging repository, never a release repository, so the
            daily job that deletes expired bundles
            (``microcosm-delete-expired-bundles``) can write it.
    """

    country: str
    year: int
    hf_repo: str
    filename: str
    engine_module: str
    engine_class: str
    engine_package: str
    variant: str = DEFAULT_VARIANT
    # Keyword-only, so ``variant`` stays the eighth positional argument now
    # that every entry must name its release.
    release: str = field(kw_only=True)
    staged_bundle_repo: str = field(kw_only=True)
    build_folder_filename: str | None = None

    @property
    def dataset_filenames(self) -> tuple[str, ...]:
        """The dataset file names a build of this entry may declare."""
        if self.build_folder_filename is None:
            return (self.filename,)
        return (self.filename, self.build_folder_filename)

    @property
    def key(self) -> tuple[str, int, str]:
        """The ``(country, year, variant)`` registry key for this spec."""
        return (self.country, self.year, self.variant)

    @property
    def hf_url(self) -> str:
        """``filename``'s ``hf://`` URL at the repository's root.

        It names the entry in messages such as :func:`register`'s. No
        repository holds a dataset file at its root any more; each build's
        file is in ``releases/<release>/<build>/``.
        """
        return f"hf://{self.hf_repo}/{self.filename}"


#: The published-dataset registry. Keys are ``(country, year, variant)``; the
#: lowest-friction way to publish a new population is one entry here.
REGISTRY: dict[tuple[str, int, str], DatasetSpec] = {}


def register(spec: DatasetSpec) -> DatasetSpec:
    """Add ``spec`` to :data:`REGISTRY`, refusing to silently shadow a key.

    Raises:
        ValueError: If a different spec is already registered for the same
            ``(country, year, variant)`` — re-registering the *same* spec is a
            no-op so re-import is safe.
    """
    existing = REGISTRY.get(spec.key)
    if existing is not None and existing != spec:
        raise ValueError(
            f"A different dataset is already registered for {spec.key}: "
            f"{existing.hf_url} (refusing to shadow it with {spec.hf_url})."
        )
    REGISTRY[spec.key] = spec
    return spec


def spec_for_release(release: str) -> DatasetSpec:
    """The one :data:`REGISTRY` entry whose ``release`` is ``release``.

    Raises:
        ValueError: If no entry, or more than one, names ``release``.
    """
    matches = [spec for spec in REGISTRY.values() if spec.release == release]
    if len(matches) != 1:
        found = "no entry" if not matches else f"{len(matches)} entries"
        raise ValueError(
            f"The dataset registry has {found} for release {release!r}; "
            "exactly one entry must name it."
        )
    return matches[0]


# ---------------------------------------------------------------------------
# Published datasets. One entry per (country, year). Artifacts live on the Hub.
# ---------------------------------------------------------------------------

#: Where staged bundles of the US releases' builds go: the US staging
#: repository, which also holds the US builds' staging run files under
#: ``runs/<run ID>/``.
_US_STAGING_REPOSITORY = "policyengine/populace-us-staging"
#: Where staged bundles of the UK releases' builds go: the UK staging
#: repository, which also holds the UK builds' staging run files. The build
#: package names it too (``microcosm.build.uk_runtime.staging``
#: ``UK_STAGING_REPOSITORY``), and a test keeps the two equal: this package
#: cannot import the build package. Bundles UK builds staged in the UK
#: release repository before December 2026 stay there until they are deleted
#: by name.
_UK_STAGING_REPOSITORY = "policyengine/populace-uk-staging"

register(
    DatasetSpec(
        # The June 2023 build, populace-uk-2023-dd68c73-4aa4b14-20260619T023711Z.
        # The UK switch moved it into its own folder as the only and current
        # build of release populace-uk-2023, under its old release ID; the
        # loader reads it there. No new builds publish to this release.
        country="uk",
        year=2023,
        variant=DEFAULT_VARIANT,
        hf_repo="policyengine/populace-uk-private",
        filename="populace_uk_2023.h5",
        engine_module="policyengine_uk.data",
        engine_class="UKSingleYearDataset",
        engine_package="policyengine-uk",
        release="populace-uk-2023",
        staged_bundle_repo=_UK_STAGING_REPOSITORY,
    )
)

register(
    DatasetSpec(
        # microcosm#823: the UK 2024-25 national release is the default UK
        # load. It stayed off the default variant until its first certified
        # build was made current (review of #966; Max's #823 ruling).
        # resolve("uk") picks the latest default-variant year, so it loads
        # this release's current build in releases.json; the June 2023
        # artifact stays at ("uk", 2023).
        country="uk",
        year=2025,
        variant=DEFAULT_VARIANT,
        hf_repo="policyengine/populace-uk-private",
        filename="microcosm_uk_2024_25.h5",
        engine_module="policyengine_uk.data",
        engine_class="UKSingleYearDataset",
        engine_package="policyengine-uk",
        release="microcosm-uk-2024-25-national",
        staged_bundle_repo=_UK_STAGING_REPOSITORY,
    )
)

register(
    DatasetSpec(
        # microcosm#762 A18: the dense joint national + local UK build. It
        # carries every constituency and local authority at K=15 clones per
        # spine household. A new dense build becomes current when it is
        # promoted, or published with --make-current, through
        # microcosm-publish-release-build, and the loader reads it there.
        country="uk",
        year=2025,
        variant="dense",
        hf_repo="policyengine/populace-uk-private",
        filename="microcosm_uk_2024_25_dense.h5",
        engine_module="policyengine_uk.data",
        engine_class="UKSingleYearDataset",
        engine_package="policyengine-uk",
        release="microcosm-uk-2024-25-dense",
        staged_bundle_repo=_UK_STAGING_REPOSITORY,
    )
)

# Each UK local-area release, microcosm-uk-2024-25-local-k<N> with artifact
# microcosm_uk_2024_25_local_k<N>.h5 (microcosm#898), gets its own entry,
# keyed ("uk", 2025, "local-k<N>"), as test_support's uk_local_release_spec
# builds it; the US local-area release below is the separate key
# ("us", 2024, "local"). The pull request that authorizes a k's first
# publication adds its registry entry (docs/release-contract.md, C5).
# microcosm.data.contract.publishes_to_build_folder admits the release only
# once an entry here names it, and microcosm-publish-release-build refuses it
# before then.

register(
    DatasetSpec(
        country="us",
        year=2024,
        variant=DEFAULT_VARIANT,
        hf_repo="policyengine/populace-us",
        filename="populace_us_2024.h5",
        engine_module="policyengine_us.data",
        engine_class="USSingleYearDataset",
        engine_package="policyengine-us",
        # Every US national build goes into this release (microcosm#1570).
        # New builds declare the new file name; the builds the switch moved
        # keep populace_us_2024.h5.
        release="microcosm-us-2024-national",
        staged_bundle_repo=_US_STAGING_REPOSITORY,
        build_folder_filename="microcosm_us_2024.h5",
    )
)

register(
    DatasetSpec(
        country="us",
        year=2024,
        variant="local",
        hf_repo="policyengine/populace-us",
        filename="populace_us_2024_acs_local.h5",
        engine_module="policyengine_us.data",
        engine_class="USSingleYearDataset",
        engine_package="policyengine-us",
        # The ACS local-area builds. Their release manifests declare no
        # compatibility lists, which the local-area contract does not ask
        # for, so the loader certifies each for exactly the policyengine-us
        # and policyengine-core it was built with. The builds published
        # before December 2026 declare populace_us_2024_acs_local.h5, and
        # the build published on 2026-12-07 microcosm_us_2024_acs_local.h5.
        release="microcosm-us-2024-local",
        staged_bundle_repo=_US_STAGING_REPOSITORY,
        build_folder_filename="microcosm_us_2024_acs_local.h5",
    )
)
