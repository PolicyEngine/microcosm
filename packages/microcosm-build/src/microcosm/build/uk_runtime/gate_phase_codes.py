"""Each UK gate battery phase's own code, and the check that refuses a stale one.

A gate battery's phases run one kernel's code, and that kernel's hash is the
code they share. What only one phase's gates compute through is that phase's
own code, a source hash its node carries as its ``<phase>_code`` parameter,
so no other phase's own key carries it (microcosm#931 ruling 6): the spine
gates' assembled and transferred phases (:data:`UK_SPINE_GATE_PHASE_CODE`)
and the full build's preflight and calibrated gates
(:data:`UK_FULL_GATE_PHASE_CODE`).

The four functions and two tables lived in ``graph_evidence`` and
``graph_terminal``, which define the gate kernels and which every spine
stage kernel, the dense population kernels and the export kernels hash too,
so an edit to a phase's list of modules re-keyed every node whose kernel
hashes either file, and every node after one. They moved here unchanged in
what they hash, with the one check both batteries call (microcosm#931,
ruled 9 Nov (late)). Only the graph construction, which sets each node's
parameter, and that check read this module. The check is listed
refusal-only in test_uk_graph, and no kernel hashes this module: a phase's
own code reaches its key through the parameter, which node_key hashes, and
both gate kernels' runs call :func:`require_current_phase_code` before they
evaluate anything, so a node whose parameter differs from the code this
process computes is refused whenever its kernel runs; the spine gates'
refusal was ruled on 9 Nov (late) too. A record stored under the node's key
is reused without running the kernel, so the check does not guard a cache
hit.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import cache
from types import MappingProxyType

from microcosm.graph import source_hash


@cache
def uk_spine_assembled_only_code_hash() -> str:
    """The source hash of the code only the assembled spine phase computes
    through: the ONS household type domain its enum gate checks
    (``frs_relationships``), which no transferred-phase gate reads.

    So the transferred phase's own key leaves it out, though an edit to it
    still re-keys the transferred gate, through the ``frs_relationships``
    stage, whose module it is, and every stage after it. Hashed once per
    process, as for the calibrated gates' own code
    (:func:`uk_terminal_only_code_hash`).
    """
    from . import frs_relationships

    return source_hash(frs_relationships)


@cache
def uk_spine_transferred_only_code_hash() -> str:
    """The source hash of the code only the transferred spine phase computes
    through, which the assembled gate's key leaves out.

    That is what the stage-health checks only the transferred phase declares
    compute through: the energy rake's published level and NEED margins
    (``energy_pricing``); the bus travel, bus pricing, bus support pricing,
    consumption basis and gambling checks' published facts and pricing
    (``nts_bus_travel``, ``bus_use_incidence``, ``bus_fare_pricing``,
    ``bus_support_pricing``, ``etb_services``, ``lcfs_consumption``,
    ``donor_aging``, ``gambling_participation``, the shared ledger's
    calendar-year weights, and the vendored-fact reader with the chronicle
    feed and its schema epochs); the annual income spells check
    (``frs_annual_income``); the apprentice draw's take-up contract
    (``take_up_contract``); the latent-attribute checks' binomial band
    (``stochastic_assignment``); the band donor check's copy-id fields,
    through which it reads a capped seating's seats from the frame
    (``copy_id_table``; microcosm#931); the copy area check's agreement of
    each copy with its parent (``copy_agreement``; microcosm#931), with its
    two holds on the copies placed again (microcosm#1815): their council tax
    carried to their own authority (``spine_council_tax`` at
    ``council_tax_band_d``'s Band D) and each England and Wales owner's home
    read off its (MSOA, band) cell, else its constituency, as the area home
    values read it (``area_home_values``, the value block's loader
    ``stock_cells`` with the knots check, digest and pooling ladder it
    computes through, ``weighted_quantiles``, ``derived_resource`` and
    ``stock_cell_declarations`` through ``cell_pooling``, microcosm#1521; the
    constituency reader ``property_localisation`` and the owner tenures of
    ``tenure_constants``); the float tolerance its exact
    identities are held to (``float_tolerance``) and the band donor stage's
    seating names and columns it reads (``support_channel_names``,
    microcosm#1815);
    and the council-tax check's reductions held within each household's bill
    (``bounded_amounts``; microcosm#931). Its enum gate also checks the CGT
    asset type domain (``cgt_asset_type``), and its geography ladder gate
    (``uk_geography_ladder``, microcosm#931) computes through the ladder's
    evaluator (``geography_ladder``), the local-authority resolution it
    checks each row against (``local_authority_input``), the household
    weights it reads (``terminal_gates``) and the engine tables of the gate
    surface it is handed (``microcosm.frame.materialize``). The FRS region
    codes it reads too (``rowwise_geography``) are in the spine gate kernel's
    own hash, since the area mapping check both phases declare computes
    through them (microcosm#931).

    The assembled gate's own key, on which every later spine stage's chains,
    therefore carries none of them (the re-review of microcosm#1420, E;
    microcosm#931 ruling 6). An edit to one still re-keys the assembled gate
    wherever a stage before it hashes the module. Stages at or before
    ``area_brma``, the assembled phase's last since it took ``frs_brma``'s
    place, hash nine of them: ``copy_id_table``, which the root stage binds;
    ``stochastic_assignment`` and ``take_up_contract``;
    ``frs_annual_income``, the module of ``frs_annual_income_spells``; the
    vendored-fact reader, the chronicle feed and its schema epochs, which
    ``frs_hmrc_spine_leaves`` binds; ``microcosm.frame.materialize``, which
    ``frs_legacy_proxies`` binds; and ``local_authority_input``, which the
    local-authority stage before ``area_brma`` binds (``local_authority``;
    microcosm#931). So an edit to any of the nine re-keys every spine node
    from the first stage that hashes it onwards, the assembled gate
    included. No stage before that gate hashes the other twenty-seven, so an
    edit to one of those re-keys the stages that hash it, those after them and the
    transferred gate, never the assembled gate. Hashed once per process, as
    the assembled phase's own code is.
    """
    import microcosm.frame.materialize as frame_materialize

    from .. import (
        bounded_amounts,
        cell_pooling,
        chronicle_epoch,
        copy_agreement,
        derived_resource,
        stochastic_assignment,
        weighted_quantiles,
    )
    from .. import ledger_targets as shared_ledger_targets
    from . import (
        area_home_values,
        bus_fare_pricing,
        bus_support_pricing,
        bus_use_incidence,
        cgt_asset_type,
        chronicle_feed,
        copy_id_table,
        council_tax_band_d,
        donor_aging,
        energy_pricing,
        etb_services,
        float_tolerance,
        frs_annual_income,
        gambling_participation,
        geography_ladder,
        lcfs_consumption,
        ledger_fact_vendoring,
        local_authority_input,
        nts_bus_travel,
        property_localisation,
        spine_council_tax,
        stock_cell_declarations,
        stock_cells,
        support_channel_names,
        take_up_contract,
        tenure_constants,
        terminal_gates,
    )

    return source_hash(
        energy_pricing,
        lcfs_consumption,
        bus_fare_pricing,
        bus_support_pricing,
        bus_use_incidence,
        nts_bus_travel,
        etb_services,
        gambling_participation,
        donor_aging,
        frs_annual_income,
        take_up_contract,
        cgt_asset_type,
        stochastic_assignment,
        chronicle_feed,
        chronicle_epoch,
        ledger_fact_vendoring,
        shared_ledger_targets,
        copy_id_table,
        copy_agreement,
        bounded_amounts,
        geography_ladder,
        local_authority_input,
        terminal_gates,
        frame_materialize,
        spine_council_tax,
        council_tax_band_d,
        property_localisation,
        tenure_constants,
        float_tolerance,
        support_channel_names,
        area_home_values,
        stock_cells,
        stock_cell_declarations,
        cell_pooling,
        weighted_quantiles,
        derived_resource,
    )


#: Each spine gate phase's own code: the hash of what only that phase's gates
#: compute through, which its node carries as its ``<phase>_code`` parameter
#: and the spine gate kernel checks before it evaluates anything
#: (:func:`require_current_phase_code`), so no other phase's own key carries
#: it. An edit there still re-keys the other phase wherever a node upstream of
#: it hashes the module, as each function's docstring says. The code both
#: phases compute through is the gate kernel's own hash (microcosm#931 ruling
#: 6); test_uk_graph derives each phase's share from the gates it declares.
UK_SPINE_GATE_PHASE_CODE: Mapping[str, Callable[[], str]] = MappingProxyType(
    {
        "assembled": uk_spine_assembled_only_code_hash,
        "transferred": uk_spine_transferred_only_code_hash,
    }
)


@cache
def uk_terminal_only_code_hash() -> str:
    """The source hash of the code only the calibrated gates compute through.

    The source preflight runs the gate kernel's code and the dense solve keys
    on the preflight, so the code only the terminal phase computes through
    keys the calibrated node through its ``end_code`` parameter, not the
    kernel's hash (microcosm#1306 review; microcosm#931 ruling 6), and the
    preflight's own key, and with it the solve's, carries none of it. An edit
    to one of these modules re-keys the calibrated gates and what follows
    them, and re-solves too wherever a node upstream of the solve hashes the
    module, as a spine stage, a target or problem kernel, a population kernel
    or the dense solve itself does for most of them. Nine never re-solve, on
    any line: ``high_value_home_gates``, ``microcosm.diagnostics``' catalogs,
    ``calibrate.hierarchy_labels``, the target loss attribution,
    ``input_mass_policy``, ``cgt_projection``, ``source_runtime``,
    ``cut_reference`` and ``reference_surface``. ``uk_runtime.diagnostics``
    re-solves only the national line, whose problem kernel hashes it.
    ``calibration_run`` and ``release_certification`` re-solve only on a
    bound spine, whose kernel hashes both, and ``microcosm.build.trace`` on
    a bound spine and in the in-graph build, whose spine check nodes hash it
    too. Fifteen that upstream of the solve only the spine's stage and check
    nodes hash re-solve only in the in-graph build (the shared check runner
    and the check-results file model the calibrated stages save through:
    ``check_run``, ``graph_check_runs``, ``microcosm.diagnostics``'
    ``check_results`` and schema, 2.1 · 2; ``donor_aging``, the shared
    ``microcosm.build.donor_aging`` and ``donor_aging_declaration``,
    ``etb_services``, ``etb_vat``, ``frs_take_up``, ``hmrc_capital_gains``,
    ``household_lineage``, ``source_lineage``, ``take_up_contract``,
    ``uc_capital_coherence``). That is the terminal branch of the full gate
    kernel's run, and what the terminal gates compute through beyond the
    preflight's:

    - the release input coverage of the frame the release writes, which is a
      check of its own beside the preflight's of the committed manifest: the
      frame surface it reads (``national_frame``, with the engine adapter's
      contracts and ``microcosm.frame.materialize``), the cut's reference
      surface it requires (``reference_surface``) and the true-source counts
      it withholds by (``receipt_counts``; microcosm#1095);
    - the high-value homes evidence, on the calibrated pool alone
      (``high_value_home_gates``, with the tenure categories behind its
      owner mask, ``tenure_constants``, and the disclosure floor it reads
      from ``receipt_counts``). ``high_value_homes`` itself is in the kernel's
      hash, since the preflight's target-surface evidence reads its metric
      names, and the target kernels hash it too, so an edit to it re-solves:
      a disclosure fix between two builds that must reuse the solve belongs
      in ``high_value_home_gates`` alone. ``calibrate.geography_constants``,
      which the preflight's ledger parity reads, is in the kernel's hash too;
    - the check runs the calibrated stages run in, and the saved stages they
      return (``check_run``, ``graph_check_runs``,
      ``microcosm.diagnostics.check_results`` and ``schema``, and the trace
      record a run keeps, ``microcosm.build.trace``; 2.1 · 2): the source
      preflight evaluates its stage outside any check run, and the build
      records its outcomes into the part after the graph;
    - the calibration diagnostics the calibrated node publishes as schema 9:
      ``uk_runtime.diagnostics``, with its consumption drift
      (``domestic_energy_targets``, ``energy_pricing``, ``etb_vat``,
      ``lcfs_consumption``) and label choices (``local_authority_input``,
      ``calibrate.hierarchy_labels``); ``microcosm.calibrate``'s
      diagnostics, target loss attribution and solve; and
      ``microcosm.diagnostics``' catalogs and schema;
    - the solved problem and result it decodes (``microcosm.calibrate``'s
      artifacts, matrix and monetary binding), the frame it rebuilds
      (``graph_population``), the area-support summary (``local_rowwise``),
      the support floors, admin anchors and CGT projection it builds the
      gate context with (``support_floor``, ``etb_services``,
      ``cgt_projection``, ``donor_aging``, and the runner's admin totals
      and projection artifact, ``calibration_run``), the WAS support bounds'
      aging on their donors' declared plans (``donor_aging``'s resolver, on
      the shared plan reader and kernel, ``donor_aging_declaration`` and
      ``microcosm.build.donor_aging``), the input-mass reference
      (``weighted_integrity``), whose candidate carriers it counts in true
      source households through the shared lineage reader on the UK's copy
      lineage (``source_lineage``, ``household_lineage``) and whose signed
      exclusions it keys by the cut's reference releases (``cut_reference``;
      microcosm#1095) and reads, as the support floors read theirs, with the
      review core's strict reader and review windows
      (``microcosm.build.declared_registers``; microcosm#1759), and the
      fit-weight records it rehydrates (``release_certification``);
    - the terminal gates' evaluators: the input-mass parity on the shared
      rule (``input_mass_policy``, with its receipts' date and staleness
      rules in ``microcosm.build.reviewed_exclusions``, which the target
      kernels hash too, so an edit there re-solves, and the structural skip
      it applies, ``input_mass``; microcosm#931, microcosm#2088), the CGT
      projection fence's conditioning facts (``hmrc_capital_gains``, read
      through the vendored-fact reader, the chronicle feed and its schema
      epochs), the take-up signal
      (``frs_take_up``, ``take_up_contract``, ``dfe_spring_term``), the
      column implication's property shares (``uc_capital_coherence``), the
      nonnegative columns (``source_runtime``) and the geography ladder
      (``geography_ladder``, ``rowwise_geography``).

    Hashed once per process, as the code was imported: an edit to the files
    while a build runs cannot fail the calibrated gates after the solve.
    """
    import microcosm.calibrate._target_loss_attribution as target_loss_attribution
    import microcosm.calibrate.artifacts as calibrate_artifacts
    import microcosm.calibrate.diagnostics as calibrate_diagnostics
    import microcosm.calibrate.hierarchy_labels as hierarchy_labels
    import microcosm.calibrate.matrix as calibrate_matrix
    import microcosm.calibrate.monetary_binding as monetary_binding
    import microcosm.calibrate.solve as calibrate_solve
    import microcosm.diagnostics.catalogs as diagnostics_catalogs
    import microcosm.diagnostics.check_results as check_results
    import microcosm.diagnostics.schema as diagnostics_schema
    import microcosm.frame.materialize as frame_materialize
    from microcosm.frame import table_copies as frame_table_copies
    from microcosm.frame.adapters import policyengine_uk as uk_engine_adapter

    from .. import (
        check_run,
        chronicle_epoch,
        declared_registers,
        donor_aging_declaration,
        input_mass,
        input_mass_policy,
        reviewed_exclusions,
        source_lineage,
        trace,
    )
    from .. import donor_aging as shared_donor_aging
    from . import (
        calibration_run,
        cgt_projection,
        chronicle_feed,
        cut_reference,
        dfe_spring_term,
        diagnostics,
        domestic_energy_targets,
        donor_aging,
        energy_pricing,
        etb_services,
        etb_vat,
        frs_take_up,
        geography_ladder,
        graph_check_runs,
        graph_population,
        high_value_home_gates,
        hmrc_capital_gains,
        household_lineage,
        lcfs_consumption,
        ledger_fact_vendoring,
        local_authority_input,
        local_rowwise,
        national_frame,
        receipt_counts,
        reference_surface,
        release_certification,
        rowwise_geography,
        source_runtime,
        support_floor,
        take_up_contract,
        tenure_constants,
        uc_capital_coherence,
        weighted_integrity,
    )

    return source_hash(
        national_frame,
        uk_engine_adapter,
        frame_materialize,
        reference_surface,
        receipt_counts,
        high_value_home_gates,
        diagnostics_catalogs,
        diagnostics_schema,
        check_run,
        graph_check_runs,
        check_results,
        trace,
        hierarchy_labels,
        diagnostics,
        calibrate_diagnostics,
        target_loss_attribution,
        calibrate_artifacts,
        calibrate_matrix,
        monetary_binding,
        calibrate_solve,
        graph_population,
        frame_table_copies,
        local_rowwise,
        support_floor,
        geography_ladder,
        rowwise_geography,
        release_certification,
        weighted_integrity,
        declared_registers,
        source_lineage,
        household_lineage,
        cut_reference,
        input_mass,
        input_mass_policy,
        reviewed_exclusions,
        calibration_run,
        etb_services,
        etb_vat,
        domestic_energy_targets,
        energy_pricing,
        lcfs_consumption,
        cgt_projection,
        donor_aging,
        donor_aging_declaration,
        shared_donor_aging,
        hmrc_capital_gains,
        frs_take_up,
        take_up_contract,
        dfe_spring_term,
        uc_capital_coherence,
        tenure_constants,
        source_runtime,
        local_authority_input,
        ledger_fact_vendoring,
        chronicle_feed,
        chronicle_epoch,
    )


@cache
def uk_preflight_only_code_hash() -> str:
    """The source hash of the code only the source preflight computes
    through: the shared ledger's registry parity report, behind the ledger
    compile parity gates only the preflight declares
    (``microcosm.build.ledger_targets``).

    The preflight's node carries it as its ``preflight_code`` parameter, so
    the calibrated gates' own key leaves it out (microcosm#931 ruling 6). An
    edit to it re-keys the preflight, the solve after it and the calibrated
    gates through them, and every other node that hashes it: the full build's
    target compilation, selection, measures and problem, the national line's
    targets, problem and gates, and in the in-graph build the
    ``etb_services`` and ``lcfs_consumption`` stages and the transferred
    spine gate, whose own code it is too. Hashed once per process, as the
    calibrated gates' own code is.
    """
    from .. import ledger_targets as shared_ledger_targets

    return source_hash(shared_ledger_targets)


#: Each full gate phase's own code: the hash of what only that phase computes
#: through, which its node carries as its ``<phase>_code`` parameter and the
#: kernel checks before it evaluates anything
#: (:func:`require_current_phase_code`). The code both phases compute through
#: is the gate kernels' shared hash (microcosm#931 ruling 6); test_uk_graph
#: derives each phase's share from the gates it declares and the branch of the
#: kernel's run it takes.
UK_FULL_GATE_PHASE_CODE: Mapping[str, Callable[[], str]] = MappingProxyType(
    {
        "preflight": uk_preflight_only_code_hash,
        "end": uk_terminal_only_code_hash,
    }
)


def require_current_phase_code(
    params: Mapping[str, object], phase: str, *, battery: str
) -> None:
    """Refuse a gate node unless its ``<phase>_code`` parameter is its phase's
    own code as this process computes it (microcosm#931, ruled 9 Nov (late)).

    ``battery`` is ``"spine"`` or ``"full"``, the battery whose table holds the
    phase's code (:data:`UK_SPINE_GATE_PHASE_CODE`,
    :data:`UK_FULL_GATE_PHASE_CODE`); a phase its table leaves out computes
    through nothing of its own, and its node must carry no parameter. The
    graph construction sets the parameter, and node_key hashes it. A node
    with a stale or missing parameter, one declared in another process for
    instance, is refused whenever its kernel runs, before the kernel
    evaluates anything, so no gate evaluates its phase under a key that names
    other phase code. A record stored under the node's key is reused without
    running the kernel, so the check does not guard a cache hit. The check
    reads only its arguments and the phase's code, and writes nothing, so it
    cannot change what its caller computes: test_uk_graph lists it as
    refusal-only, and no gate kernel's hash binds this module.
    """
    tables = {"spine": UK_SPINE_GATE_PHASE_CODE, "full": UK_FULL_GATE_PHASE_CODE}
    if battery not in tables:
        raise ValueError(f"No UK gate battery {battery!r} carries phase codes.")
    code = tables[battery].get(phase)
    if params.get(f"{phase}_code") != (None if code is None else code()):
        raise ValueError(
            f"UK {battery} gate {phase}-only code differs from its declared binding."
        )
