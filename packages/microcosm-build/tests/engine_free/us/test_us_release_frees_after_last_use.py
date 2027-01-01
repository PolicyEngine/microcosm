"""The US release tool's ``_main`` frees large objects after their last use.

``_main`` is one long function, so a local it never deletes stays alive until
the run ends. These tests read the function's syntax tree, and execute slices
of its statements, to check that each large object is deleted, rebound to
``None``, or never bound to a local, once nothing reads it.
"""

# ruff: noqa: F403, F405
import json
import re
import textwrap
import weakref

from microcosm.build.gate_battery import GateStatus
from microcosm.calibrate import DroppedConstraintMatrix
from test_support.microcosm_build.us_national_gate_battery import (
    open_national_check_run,
)
from test_support.microcosm_build.us_post_export_scoring import *

#: The calls that make ``_main``'s ten donor tables, one per imputation stage:
#: four read a file each, and six build a table from the shared SIPP December
#: rows, which ``_main`` deletes after the last of those stages.
_DONOR_TABLE_CALLS = (
    "build_sipp_2023_child_disability_donor",
    "build_sipp_2023_financial_asset_donor",
    "build_sipp_2023_head_start_donor",
    "build_sipp_2023_ssi_disability_donor",
    "build_sipp_2023_vehicle_donor",
    "build_sipp_2023_voluntary_filing_donor",
    "load_org_2024_donor",
    "load_scf_2022_auto_loan_donor",
    "load_scf_2022_financial_asset_donor",
    "load_sipp_2023_tip_donor",
)


#: Locals of ``_main`` that hold an object this module checks is freed.
_FREED_NAMES = frozenset(
    {
        "acs_predictor_join_result",
        "base_frame",
        "ladder_outcome",
        "release_engine",
        "result",
    }
)
#: Attributes through which such a local reaches another large object.
_HOLDING_ATTRIBUTES = frozenset(
    {"frame", "matrix", "problem", "refit", "result", "selection"}
)
#: Calls whose result holds their arguments, or a copy of them.
_CONTAINER_CALLS = frozenset(
    {
        "SimpleNamespace",
        "copy",
        "deepcopy",
        "dict",
        "frozenset",
        "list",
        "partial",
        "set",
        "tuple",
    }
)
#: Methods that store their arguments in the object they are called on.
_STORING_METHODS = frozenset(
    {"add", "append", "extend", "insert", "setdefault", "update"}
)
#: The places in ``_main`` that bind another name, or put a container, a copy
#: or a loop variable, on one of those objects or a large part of one, in
#: source order. Any other would keep the object alive after ``_main`` frees
#: it.
_EXPECTED_ALIAS_BINDINGS = (
    # The pre-selection frame on the frozen-support path. It is another object
    # than the base_frame released after the export check, and this change
    # leaves it alive until _main returns (a follow-up).
    "selection_candidate_frame = base_frame",
    # The join's frame becomes the working frame; the result is deleted.
    "base_frame = acs_predictor_join_result.frame",
    # Rebound to the matrix-free result before the export.
    "result = ladder_outcome.result",
    # The outcome's copy holding the matrix-free result replaces the original.
    "ladder_outcome = dataclasses.replace(ladder_outcome, result=result)",
)


class _LargeObject:
    """A stand-in for a frame or table that a weak reference can follow."""


def _called_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def _arguments(call: ast.Call) -> list[ast.expr]:
    return [*call.args, *(keyword.value for keyword in call.keywords)]


def _holds_a_freed_object(node: ast.AST) -> bool:
    """Whether an expression evaluates to, or contains, a checked object."""
    if isinstance(node, ast.Name):
        return node.id in _FREED_NAMES
    if isinstance(node, ast.Attribute):
        return node.attr in _HOLDING_ATTRIBUTES and _holds_a_freed_object(node.value)
    if isinstance(node, (ast.Starred, ast.NamedExpr)):
        return _holds_a_freed_object(node.value)
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return any(_holds_a_freed_object(element) for element in node.elts)
    if isinstance(node, ast.Dict):
        return any(
            value is not None and _holds_a_freed_object(value) for value in node.values
        )
    if isinstance(node, ast.IfExp):
        return _holds_a_freed_object(node.body) or _holds_a_freed_object(node.orelse)
    if isinstance(node, ast.BoolOp):
        return any(_holds_a_freed_object(value) for value in node.values)
    if isinstance(node, ast.Lambda):
        # A default argument lives as long as the lambda does, so the lambda
        # counts as holding it wherever it is kept. One passed straight to a
        # call that keeps nothing of it, as a call that keeps only its
        # verdict, is freed when the call returns.
        return any(
            default is not None and _holds_a_freed_object(default)
            for default in (*node.args.defaults, *node.args.kw_defaults)
        )
    if isinstance(node, ast.Call):
        name = _called_name(node)
        if name in _CONTAINER_CALLS:
            return any(_holds_a_freed_object(argument) for argument in _arguments(node))
        if name == "replace":
            # dataclasses.replace keeps every field it is not given, and
            # stores every field it is given.
            return any(_holds_a_freed_object(argument) for argument in _arguments(node))
        if name == "getattr" and len(node.args) >= 2:
            attribute = node.args[1]
            return (
                isinstance(attribute, ast.Constant)
                and attribute.value in _HOLDING_ATTRIBUTES
                and _holds_a_freed_object(node.args[0])
            )
    return False


def _alias_sites(function: ast.FunctionDef) -> list[tuple[int, str]]:
    """Where ``function`` makes a checked object reachable another way."""
    sites = []
    for node in ast.walk(function):
        if (
            isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.NamedExpr))
            and node.value is not None
            and _holds_a_freed_object(node.value)
        ):
            sites.append((node.lineno, ast.unparse(node)))
        elif isinstance(node, (ast.For, ast.comprehension)) and _holds_a_freed_object(
            node.iter
        ):
            sites.append((node.iter.lineno, ast.unparse(node.iter)))
        elif isinstance(node, ast.withitem) and _holds_a_freed_object(
            node.context_expr
        ):
            sites.append((node.context_expr.lineno, ast.unparse(node.context_expr)))
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _STORING_METHODS
            and any(_holds_a_freed_object(argument) for argument in _arguments(node))
        ):
            sites.append((node.lineno, ast.unparse(node)))
        elif (
            isinstance(node, ast.Call)
            and _called_name(node) == "setattr"
            and len(node.args) >= 3
            and _holds_a_freed_object(node.args[2])
        ):
            sites.append((node.lineno, ast.unparse(node)))
        elif (
            isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node is not function
            and any(
                default is not None and _holds_a_freed_object(default)
                for default in (*node.args.defaults, *node.args.kw_defaults)
            )
        ):
            # A nested function is bound to a local, which keeps its default
            # arguments as long as the function object lives.
            sites.append((node.lineno, ast.unparse(node.args)))
    return sorted(sites)


def _main_function(builder) -> ast.FunctionDef:
    _, tree = _function_source(builder, "_main")
    (function,) = tree.body
    return function


def _name_lines(function: ast.AST, name: str, context: type) -> list[int]:
    return sorted(
        node.lineno
        for node in ast.walk(function)
        if isinstance(node, ast.Name)
        and node.id == name
        and isinstance(node.ctx, context)
    )


def _deletes(function: ast.FunctionDef, name: str) -> list[ast.Delete]:
    return [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Delete)
        and any(
            isinstance(target, ast.Name) and target.id == name
            for target in node.targets
        )
    ]


def _single_top_level_delete(function: ast.FunctionDef, name: str) -> int:
    """The index in ``_main``'s body of its one ``del <name>`` statement."""
    (deleted,) = _deletes(function, name)
    # A top-level statement runs on every path that reaches it, not only
    # inside one branch.
    return function.body.index(deleted)


def _single_top_level_release(function: ast.FunctionDef, name: str) -> int:
    """The index in ``_main``'s body of its one ``<name> = None`` statement.

    ``_main`` frees such an object by rebinding its name to ``None``, as it
    did while gate-shadow lambdas read them: ruff reports a lambda's read of
    a name deleted later in the function as a read of an undefined name.
    """
    assert _deletes(function, name) == []
    (released,) = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Assign) and ast.unparse(node) == f"{name} = None"
    ]
    # A top-level statement runs on every path that reaches it, not only
    # inside one branch.
    return function.body.index(released)


#: The release tool's module-level functions, classes and variables, by name,
#: each with every statement that defines or rebinds it, in source order.
_ToolDefinitions = dict[str, list[ast.stmt]]


def _tool_definitions(builder) -> _ToolDefinitions:
    """The release tool's module-level definitions, with file line numbers."""
    tool = ast.parse(Path(builder.__file__).read_text())
    definitions: _ToolDefinitions = {}
    for node in tool.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            definitions.setdefault(node.name, []).append(node)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            # A variable such as a table of functions brings in what it names.
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                if isinstance(target, ast.Name):
                    definitions.setdefault(target.id, []).append(node)
    return definitions


def _tool_main(definitions: _ToolDefinitions) -> ast.FunctionDef:
    """``_main`` as the file defines it, with file line numbers."""
    (main,) = [
        node for node in definitions["_main"] if isinstance(node, ast.FunctionDef)
    ]
    return main


def _tool_definitions_reached(
    definitions: _ToolDefinitions, names: set[str]
) -> set[str]:
    """``names`` and every tool definition they name, transitively.

    A definition counts whether it is called or used as a value, such as a
    function put in a mapping of consumers and called through it later. A
    class brings in all its methods, and a variable what its value names.
    A name used only in a type annotation is not followed: an annotation
    runs nothing.
    """
    reached: set[str] = set()
    frontier = list(names)
    while frontier:
        name = frontier.pop()
        if name in reached:
            continue
        reached.add(name)
        for statement in definitions[name]:
            frontier.extend(_tool_definitions_named(statement, definitions))
    return reached


def _reached_after(
    definitions: _ToolDefinitions, later_statements: list[ast.stmt]
) -> set[str]:
    """The tool definitions that code after a point in ``_main`` can run.

    These are the definitions ``later_statements`` name, plus what code
    before the point can leave for later:
    - every tool class reachable from ``_main``, since an object built
      earlier, such as the build's progress reporter, can run its methods
      after the point;
    - every tool function ``_main`` uses as a value rather than calling it,
      which a local can hold until after the point;
    - what a call before the point names when ``_main`` binds its result to a
      local that it reads after the point, since that result (a closure, a
      function or an object) can run then.
    Each is followed through the definitions it names, and counts whole: a
    matrix read that such a function makes before it returns, while the
    matrix is still there, fails the scan too, and belongs in a function of
    its own.
    """
    main = _tool_main(definitions)
    named_later = set().union(
        *(
            _tool_definitions_named(statement, definitions)
            for statement in later_statements
        )
    )
    reachable_from_main = _tool_definitions_reached(
        definitions, _tool_definitions_named(main, definitions)
    )
    classes = {
        name
        for name in reachable_from_main
        if any(isinstance(statement, ast.ClassDef) for statement in definitions[name])
    }
    called = {
        id(node.func)
        for node in _walk_without_annotations(main)
        if isinstance(node, ast.Call)
    }
    functions_as_values = {
        node.id
        for node in _walk_without_annotations(main)
        if isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and id(node) not in called
        and any(
            isinstance(statement, ast.FunctionDef)
            for statement in definitions.get(node.id, ())
        )
    }
    later_nodes = {
        id(node) for statement in later_statements for node in ast.walk(statement)
    }
    read_later = {
        node.id
        for statement in later_statements
        for node in ast.walk(statement)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }
    kept_for_later: set[str] = set()
    for node in ast.walk(main):
        if (
            id(node) in later_nodes
            or not isinstance(node, (ast.Assign, ast.AnnAssign, ast.NamedExpr))
            or not isinstance(node.value, ast.Call)
        ):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        bound = {
            name.id
            for target in targets
            for name in ast.walk(target)
            if isinstance(name, ast.Name)
        }
        if bound & read_later:
            kept_for_later |= _tool_definitions_named(node.value, definitions)
    return _tool_definitions_reached(
        definitions,
        named_later | classes | functions_as_values | kept_for_later,
    )


def _walk_without_annotations(tree: ast.AST):
    """``ast.walk``, skipping argument, return and variable annotations."""
    pending = [tree]
    while pending:
        node = pending.pop()
        yield node
        for field, value in ast.iter_fields(node):
            if field in {"annotation", "returns"}:
                continue
            children = value if isinstance(value, list) else [value]
            pending.extend(child for child in children if isinstance(child, ast.AST))


def _national_stage_gates(trees: list[ast.AST]) -> set[str]:
    """The tool functions the national checks' bindings call for the stages
    ``trees`` name (``tool:`` gates, microcosm#1585 item 11)."""
    from microcosm.build.us_runtime.battery_bindings import (
        US_CHECK_SPECS,
        us_part_manifest,
    )

    stage_gates: dict[str, list[str]] = {}
    for entry in us_part_manifest("national").gates:
        stage_gates.setdefault(entry.phase, []).append(US_CHECK_SPECS[entry.gate].gate)
    named = {
        node.value
        for tree in trees
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and node.value in stage_gates
    }
    return {
        gate.removeprefix("tool:")
        for stage in named
        for gate in stage_gates[stage]
        if gate.startswith("tool:")
    }


def _tool_definitions_named(tree: ast.AST, definitions: _ToolDefinitions) -> set[str]:
    return {
        node.id
        for node in _walk_without_annotations(tree)
        if isinstance(node, ast.Name)
        and isinstance(node.ctx, ast.Load)
        and node.id in definitions
    }


def _calls_named(tree: ast.AST, name: str) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == name
    ]


def _execute(statements: list[ast.stmt], namespace: dict, label: str) -> None:
    module = ast.Module(body=statements, type_ignores=[])
    exec(compile(module, label, "exec"), namespace)


def test_main_binds_no_other_name_to_a_freed_object(builder) -> None:
    """A second name would keep an object alive after its ``del`` or drop."""
    main = _main_function(builder)
    sites = _alias_sites(main)
    assert tuple(statement for _, statement in sites) == _EXPECTED_ALIAS_BINDINGS


def test_the_alias_check_sees_each_way_of_keeping_an_object() -> None:
    """Each form below keeps ``base_frame`` or the matrix reachable."""
    keeping = (
        "kept = base_frame if flag else None",
        "kept = flag and base_frame",
        "kept = SimpleNamespace(frame=base_frame)",
        "kept = dataclasses.replace(ladder_outcome, support=support)",
        "kept = getattr(result, 'problem')",
        "kept = [result.problem.matrix]",
        "kept += [release_engine]",
        "frames.append(base_frame)",
        "for kept in (base_frame,):\n    pass",
        "with release_engine as kept:\n    pass",
        "kept = copy.copy(result)",
        "kept = functools.partial(write, result=result)",
        "kept = dataclasses.replace(outcome, result=result)",
        "setattr(holder, 'frame', base_frame)",
        "callbacks.append(lambda frame=base_frame: frame)",
        "kept = lambda frame=base_frame: frame",
        "def later(*, engine=release_engine):\n    pass",
        "kept = copy.deepcopy(result)",
        "kept = dict(frame=base_frame)",
        "kept = list((base_frame,))",
        "kept = set([release_engine])",
        "kept = tuple([base_frame])",
        "kept = frozenset({release_engine})",
        "kept: object = base_frame",
        "if (kept := base_frame) is not None:\n    pass",
        "kept = {'frame': base_frame}",
        "frames.add(base_frame)",
        "frames.extend([base_frame])",
        "frames.insert(0, base_frame)",
        "cache.setdefault('frame', base_frame)",
        "cache.update(frame=base_frame)",
        "kept = lambda *, frame=base_frame: frame",
        "kept = ladder_outcome.result.refit",
        "kept = result.selection",
    )
    harmless = (
        "total = base_frame.n('household')",
        "loss = result.final_loss",
        # A call that keeps only its verdict frees its lambda when it
        # returns.
        "verdict_of('x', lambda frame=base_frame: gate(frame), context)",
        "kept = copy.copy(settings)",
        "setattr(holder, 'frame', other_frame)",
        "kept = dataclasses.replace(options, seed=seed)",
        "frames.append(base_frame.n('household'))",
    )
    for source, expected_sites in (
        *((source, 1) for source in keeping),
        *((source, 0) for source in harmless),
    ):
        function = ast.parse("def _main():\n" + textwrap.indent(source, "    "))
        assert len(_alias_sites(function.body[0])) == expected_sites, source


def test_main_keeps_only_the_receipt_of_the_acs_predictor_join(builder) -> None:
    """The join result is deleted before the next stage rebinds base_frame."""
    main = _main_function(builder)
    deleted_at = _single_top_level_delete(main, "acs_predictor_join_result")
    deleted_line = main.body[deleted_at].lineno
    reads = _name_lines(main, "acs_predictor_join_result", ast.Load)
    assert reads and max(reads) < deleted_line
    assert max(_name_lines(main, "acs_predictor_join_result", ast.Store)) < deleted_line
    # base_frame names the join's frame until the next stage rebinds it; the
    # result must be gone by then, or it keeps that frame alive.
    (frame_read,) = [
        node.lineno
        for node in ast.walk(main)
        if isinstance(node, ast.Assign)
        and ast.unparse(node) == "base_frame = acs_predictor_join_result.frame"
    ]
    next_base_frame_binding = min(
        line for line in _name_lines(main, "base_frame", ast.Store) if line > frame_read
    )
    assert deleted_line < next_base_frame_binding
    # Only the receipt is read later.
    assert max(_name_lines(main, "acs_predictor_join_receipt", ast.Load)) > deleted_line


def test_main_frees_the_acs_join_frame_once_base_frame_is_rebound(builder) -> None:
    """Run ``_main``'s join statements: only base_frame holds the joined frame."""
    main = _main_function(builder)
    (join_at,) = [
        index
        for index, node in enumerate(main.body)
        if isinstance(node, ast.Assign)
        and any(
            getattr(target, "id", None) == "acs_predictor_join_result"
            for target in node.targets
        )
    ]
    deleted_at = _single_top_level_delete(main, "acs_predictor_join_result")
    # The fake hands its only reference to the joined frame to the result.
    unjoined = [_LargeObject()]
    joined_frame_reference = weakref.ref(unjoined[0])
    receipt = {"enabled": True, "join": {"matched_households": 3}}

    def join_acs_release_predictors(frame, **paths):
        return SimpleNamespace(frame=unjoined.pop(), receipt=receipt)

    namespace = {
        **vars(builder),
        "join_acs_release_predictors": join_acs_release_predictors,
        "base_frame": _LargeObject(),
        "args": SimpleNamespace(
            acs_person_zip=None,
            acs_person_sha256=None,
            acs_household_zip=None,
            acs_household_sha256=None,
        ),
        "telemetry": None,
    }
    _execute(
        main.body[join_at : deleted_at + 1], namespace, "<main ACS join statements>"
    )

    assert "acs_predictor_join_result" not in namespace
    assert namespace["acs_predictor_join_receipt"] == receipt
    assert namespace["base_frame"] is joined_frame_reference()
    # The next stage rebinds base_frame to its own output.
    namespace["base_frame"] = _LargeObject()
    gc.collect()
    assert joined_frame_reference() is None


def test_main_passes_each_donor_table_straight_into_its_stage(builder) -> None:
    """No local holds a donor table, so each is freed when its stage returns."""
    main = _main_function(builder)
    parents = {
        child: parent
        for parent in ast.walk(main)
        for child in ast.iter_child_nodes(parent)
    }
    donor_table_calls = [
        node
        for node in ast.walk(main)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and re.fullmatch(r"(?:build|load)_\w+_donor", node.func.id)
    ]
    assert sorted(call.func.id for call in donor_table_calls) == sorted(
        _DONOR_TABLE_CALLS
    )
    for call in donor_table_calls:
        keyword = parents[call]
        assert isinstance(keyword, ast.keyword), ast.unparse(call)
        stage = parents[keyword]
        assert isinstance(stage, ast.Call)
        assert isinstance(stage.func, ast.Name)
        assert stage.func.id.startswith("with_us_"), ast.unparse(stage.func)
    # A cached call would keep its table for the process, whatever _main does.
    for donor_table_call in _DONOR_TABLE_CALLS:
        assert not hasattr(getattr(builder, donor_table_call), "cache_info"), (
            donor_table_call
        )


def test_main_frees_base_frame_after_the_qrf_tail_gate(builder) -> None:
    """``base_frame = None`` follows the check that reads it last: the QRF
    tail gate, which takes its verdict at base weights (ruled 17 Nov 2026) and
    runs after the export input-mass check."""
    main = _main_function(builder)
    released_at = _single_top_level_release(main, "base_frame")
    released_line = main.body[released_at].lineno
    check = main.body[released_at - 1]
    assert isinstance(check, ast.Expr)
    assert _calls_named(check, "_record_qrf_tail_concentration_gate")
    (mass_check,) = _calls_named(main, "_record_export_input_mass_gate")
    assert mass_check.lineno < check.lineno
    # Every read comes before the release.
    assert max(_name_lines(main, "base_frame", ast.Load)) < released_line
    assert max(_name_lines(main, "base_frame", ast.Store)) == released_line
    (write,) = [
        node.lineno
        for node in ast.walk(main)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", None) == "write_dataset"
    ]
    assert released_line < write


def test_main_loads_the_export_reference_record_before_any_compute(builder) -> None:
    """``_main`` reads the export check's reference record once, at start, and
    hands the loaded record to the check; it binds no reference frame
    (microcosm#2088: the reference is the national line's current build)."""
    main = _main_function(builder)
    assert _calls_named(main, "load_us_frame") == []
    assert _calls_named(main, "_export_input_mass_gate") == []
    (load,) = _calls_named(main, "_load_export_input_mass_reference")
    assert [ast.unparse(argument) for argument in load.args] == [
        "args.export_input_mass_reference_record"
    ]
    assert {keyword.arg: ast.unparse(keyword.value) for keyword in load.keywords} == {
        "required": "dry_run is None"
    }
    first_refusal = min(
        call.lineno for call in _calls_named(main, "_refuse_reusing_a_certified_build")
    )
    assert load.lineno < first_refusal
    (call,) = _calls_named(main, "_record_export_input_mass_gate")
    keywords = {keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords}
    assert keywords == {
        "reference": "export_mass_reference",
        "reviewed_exclusions": "export_mass_receipts",
        "terminal_gate_failures": "terminal_gate_failures",
    }


def _reference_record():
    from microcosm.build.us_runtime.input_mass_reference import USInputMassReference

    return USInputMassReference(
        totals={"estate_income": 4.6e10},
        filename="microcosm_us_2024.h5",
        revision="populace-us-2024-current",
        sha256="a" * 64,
        vintage="2024",
        label="microcosm-us-2024-national@populace-us-2024-current",
        carriers={"estate_income": 900},
    )


def test_a_build_without_its_reference_record_stops_at_start(builder, tmp_path) -> None:
    """A build needs the record, a dry run does not, and the evidence names
    the record's path, the sha256 of the bytes read and the build it names."""
    with pytest.raises(SystemExit, match="--export-input-mass-reference-record"):
        builder._load_export_input_mass_reference(None, required=True)
    assert builder._load_export_input_mass_reference(None, required=False) == (
        None,
        {},
        None,
    )
    record = _reference_record()
    path = tmp_path / "reference.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 2,
                "kind": "us_input_mass_reference",
                "label": record.label,
                "identity": {
                    "filename": record.filename,
                    "revision": record.revision,
                    "sha256": record.sha256,
                    "vintage": record.vintage,
                },
                "totals": dict(record.totals),
                "carriers": dict(record.carriers),
            }
        )
    )
    loaded, receipts, evidence = builder._load_export_input_mass_reference(
        path, required=True
    )
    assert loaded.label == record.label and dict(loaded.totals) == dict(record.totals)
    assert receipts == {}
    assert evidence == {
        "path": str(path),
        "sha256": builder._sha256(path),
        "reference_name": record.label,
    }
    path.write_text(
        json.dumps({"schema_version": 2, "kind": "uk_input_mass_reference"})
    )
    with pytest.raises(ValueError, match="us_input_mass_reference"):
        builder._load_export_input_mass_reference(path, required=True)


#: The export input-mass check's entry in ``us/checks.json``.
_EXPORT_CHECK_ENTRY = "us_national_export_input_mass"
#: The result name ``_export_input_mass_gate`` gives, which the check's
#: binding renames to the entry's declared check.
_EXPORT_CHECK_RESULT_NAME = "input_mass_parity"


class _ExportCheckStandIn:
    """Stands in for ``_export_input_mass_gate``.

    Records each call, with whether it got the run's record and receipts. It
    holds the export frame only through a weak reference, so a test can see
    whether the code under test keeps it. Setting ``failing`` makes the
    check raise.
    """

    def __init__(self, builder, monkeypatch, export_frame, record) -> None:
        self.calls: list[dict[str, object]] = []
        self.failing = False
        self.verdict = builder.GateResult(
            name=_EXPORT_CHECK_RESULT_NAME, passed=True, details={"checked": True}
        )
        self._export_frame = weakref.ref(export_frame)
        self._record = record
        monkeypatch.setattr(builder, "_export_input_mass_gate", self.gate)

    def gate(self, candidate, reference, *, reviewed_exclusions):
        assert candidate is self._export_frame()
        self.calls.append(
            {
                "record": reference is self._record,
                "reviewed_exclusions": dict(reviewed_exclusions),
            }
        )
        if self.failing:
            raise RuntimeError("the gate failed")
        return self.verdict

    def frame_freed(self) -> bool:
        gc.collect()
        return self._export_frame() is None


def _open_check_run(builder, tmp_path):
    """Open the national check run, as every real run does."""
    return open_national_check_run(builder, tmp_path / "out")


def test_the_check_run_records_the_export_check_and_keeps_no_frame(
    builder, monkeypatch, tmp_path
) -> None:
    """Every real run opens the check run, which evaluates the check once,
    on an evidence context holding the run's record and receipts, and keeps
    its outcome. The export frame is still freed when the check returns."""
    frames = {"export": _LargeObject()}
    record = _reference_record()
    stand_in = _ExportCheckStandIn(builder, monkeypatch, frames["export"], record)
    with _open_check_run(builder, tmp_path) as check_run:
        returned = builder._record_export_input_mass_gate(
            frames["export"],
            reference=record,
            reviewed_exclusions={},
            terminal_gate_failures=[],
        )
        outcome = check_run.outcome(_EXPORT_CHECK_ENTRY)

    assert returned.verdict == stand_in.verdict and returned.blocks is False
    # The check run's evaluation is the check: one call, with the record.
    assert stand_in.calls == [{"record": True, "reviewed_exclusions": {}}]
    assert outcome is not None and outcome.status is GateStatus.PASSED
    frames.clear()
    assert stand_in.frame_freed()


@pytest.mark.parametrize(
    "earlier_failures", [True, False], ids=["earlier-failures", "clean-run"]
)
def test_the_check_run_records_an_export_check_error(
    builder, monkeypatch, tmp_path, earlier_failures
) -> None:
    """A check that raises becomes one failure line under earlier failures,
    and propagates on an otherwise-clean run. The check run records it as
    failed. The record loads at the build's start, so no step of the check's
    own comes before the gate."""
    frames = {"export": _LargeObject()}
    record = _reference_record()
    stand_in = _ExportCheckStandIn(builder, monkeypatch, frames["export"], record)
    stand_in.failing = True
    failures = ["an earlier gate failed"] if earlier_failures else []

    def check():
        return builder._record_export_input_mass_gate(
            frames["export"],
            reference=record,
            reviewed_exclusions={},
            terminal_gate_failures=failures,
        )

    with _open_check_run(builder, tmp_path) as check_run:
        if earlier_failures:
            assert check() is None
        else:
            with pytest.raises(RuntimeError) as raised:
                check()
            # The traceback holds the check's frame until it is released.
            del raised
        outcome = check_run.outcome(_EXPORT_CHECK_ENTRY)

    assert failures == (
        [
            "an earlier gate failed",
            "Input mass parity failed: evaluation error under earlier gate "
            "failures: RuntimeError: the gate failed",
        ]
        if earlier_failures
        else []
    )
    assert outcome is not None and outcome.status is GateStatus.FAILED
    # The check run's evaluation is the check, which ran once.
    assert len(stand_in.calls) == 1
    frames.clear()
    assert stand_in.frame_freed()


def test_main_frees_the_release_engine_after_writing_the_dataset(builder) -> None:
    """The engine that writes the H5 is released once the written file's
    stored-input check has run, which finishes the check run, and its failure
    lines are kept, before the export audit and the calibration NPZ that end
    the build.

    The release does not sit between the write and that check: the stored-input
    test (test_us_stored_input_register) holds the check right after the
    write. The check reads only the written file's column names and the
    module-level PolicyEngine-US system, so the engine adds nothing to the
    memory the check uses."""
    main = _main_function(builder)
    released_at = _single_top_level_release(main, "release_engine")
    released_line = main.body[released_at].lineno
    # Every read comes before the release.
    reads = _name_lines(main, "release_engine", ast.Load)
    assert reads and max(reads) < released_line
    (write,) = [
        node
        for node in main.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and getattr(node.value.func, "attr", None) == "write_dataset"
    ]
    assert ast.unparse(write.value.func.value) == "release_engine"
    written_file_check = main.body.index(write) + 1
    assert ast.unparse(main.body[written_file_check]).startswith(
        "written_file_failures, check_block = _decide_national_checks("
    )
    lines_kept = main.body[written_file_check + 1 : released_at]
    assert [ast.unparse(statement) for statement in lines_kept] == [
        "artifact_integrity_failures.extend(written_file_failures)",
        "terminal_gate_failures.extend(written_file_failures)",
    ]


def test_main_drops_the_constraint_matrix_before_rebinding_the_ladder_outcome(
    builder,
) -> None:
    """The matrix goes with the calibrated frames, before ladder_outcome's
    result is replaced, so neither name keeps it."""
    main = _main_function(builder)
    statements = [ast.unparse(node) for node in main.body]
    frames_dropped = next(
        index
        for index, text in enumerate(statements)
        if text.startswith("result = _without_calibrated_frames(")
    )
    matrix_dropped = statements.index("result = without_constraint_matrix(result)")
    ladder_rebound = next(
        index
        for index, node in enumerate(main.body)
        if index > frames_dropped
        and isinstance(node, ast.If)
        and ast.unparse(node.test)
        == "isinstance(ladder_outcome, ExactKLadderCalibration)"
    )
    assert frames_dropped < matrix_dropped < ladder_rebound
    assert statements[matrix_dropped + 1 : ladder_rebound] == []
    # The solves, which need the matrix, run before the drop.
    calibration_calls = [
        node.lineno
        for node in ast.walk(main)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None)
        in {"calibrate", "calibrate_l0_refit", "calibrate_exact_k_ladder"}
    ]
    assert calibration_calls
    assert max(calibration_calls) < main.body[matrix_dropped].lineno
    # After the drop, no tool code that can reach the calibration result reads
    # a matrix's entries: neither _main's later statements nor any tool
    # function or class they name, followed through the definitions those
    # name, reads ``.matrix`` or calls ``.estimates``. The calibrate package's
    # readers run on a dropped matrix in this module's output tests and in the
    # calibrate package's tests.
    definitions = _tool_definitions(builder)
    # The same statements as main's, with file line numbers.
    assert (
        ast.unparse(_tool_main(definitions).body[matrix_dropped])
        == (statements[matrix_dropped])
    )
    later_statements = _tool_main(definitions).body[matrix_dropped + 1 :]
    receivers = {
        call.func.id
        for statement in later_statements
        for call in ast.walk(statement)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.func.id in definitions
        # Passed the result itself or any part of it, such as result.problem.
        and any(
            isinstance(name, ast.Name) and name.id in {"result", "ladder_outcome"}
            for argument in _arguments(call)
            for name in ast.walk(argument)
        )
    }
    # No stage after the drop is passed the result since the exact-k
    # frozen-register fit left the build for the promotion part (2.1 · 5).
    assert {
        "_write_npz",
        "_write_release_calibration_diagnostics",
        "_us_build_record",
        "_assert_export_matches_calibration",
    } <= receivers
    reached = _reached_after(definitions, later_statements)
    assert receivers <= reached
    # The checks' bindings call each entry's gate by name, from outside this
    # tool: the gates of the stages run after the drop, the release checks
    # among them, run after it too.
    stage_gates = _national_stage_gates(
        [*later_statements, *(node for name in reached for node in definitions[name])]
    )
    assert {
        "_release_gate_failures",
        "_release_zero_support_target_failures",
        "_release_critical_target_fit_failures",
        "_release_soi_table_1_4_national_dollar_fit_failures",
    } <= stage_gates
    reached |= _tool_definitions_reached(definitions, stage_gates & definitions.keys())
    trees: dict[str, list[ast.AST]] = {"_main": later_statements}
    for name in reached - {"_main"}:
        trees[name] = list(definitions[name])
    later_nodes = [
        (name, node)
        for name, roots in trees.items()
        for root in roots
        for node in ast.walk(root)
    ]
    # The placeholder keeps the matrix's shape and nonzero count.
    size_reads = {
        id(node.value)
        for _, node in later_nodes
        if isinstance(node, ast.Attribute) and node.attr in {"shape", "nnz"}
    }
    assert (
        sorted(
            f"{name}, line {node.lineno}: {ast.unparse(node)}"
            for name, node in later_nodes
            if (
                isinstance(node, ast.Attribute)
                and (
                    node.attr == "estimates"
                    or (node.attr == "matrix" and id(node) not in size_reads)
                )
            )
            or (
                isinstance(node, ast.Call)
                and _called_name(node) == "getattr"
                and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and node.args[1].value in {"matrix", "estimates"}
            )
        )
        == []
    )


def test_main_clears_the_coverage_cache_after_the_start_up_check(builder) -> None:
    """The tax-benefit system the start-up check caches is not kept for the run."""
    main = _main_function(builder)
    statements = [ast.unparse(node) for node in main.body]
    # A dry run collects this check's failure instead of stopping at it, and
    # the cache is cleared in either case.
    check = statements.index(
        "with _early_release_check(dry_run, 'release_input_coverage_manifest'):\n"
        "    assert_release_input_coverage_manifest_current()"
    )
    assert statements[check + 1] == "clear_installed_list_parameter_baseline_cache()"
    assert statements.count("clear_installed_list_parameter_baseline_cache()") == 1
    # Clear the cache before the first source stage starts reading ASEC.
    (first_source,) = _calls_named(main, "load_asec_2023_weeks_unemployed_source")
    assert main.body[check + 1].lineno < first_source.lineno
    # Nothing in the build fills the cache again: neither _main's later
    # statements nor any tool function or class they name, followed through
    # the definitions those name. The reform-coverage smoke, the cache's next
    # real reader, runs at certification, in its own process; the build
    # reaches it only through the scoring plan's request-recording run.
    fillers = {
        "assert_release_input_coverage_manifest_current",
        "resolve_probe_parameter_changes",
        "installed_list_parameter_baseline",
        "_installed_parameter_stages",
        # The package functions that reach installed_list_parameter_baseline.
        "us_reform_coverage_smoke_gate",
        "_build_reform",
    }
    definitions = _tool_definitions(builder)
    # The same statements as main's, with file line numbers.
    main_in_file = _tool_main(definitions)
    assert ast.unparse(main_in_file.body[check + 1]) == statements[check + 1]
    later_statements = main_in_file.body[check + 2 :]
    reached = _reached_after(definitions, later_statements)
    trees: dict[str, list[ast.AST]] = {"_main": later_statements}
    for name in reached - {"_main"}:
        trees[name] = list(definitions[name])

    def named_by(target: str) -> set[str]:
        """The reached code that names ``target``."""
        return {
            name
            for name, roots in trees.items()
            if any(
                target in _tool_definitions_named(root, definitions) for root in roots
            )
        }

    # Named by itself or through a module attribute, called or passed on (as
    # to functools.partial or a shadow-gate lambda).
    assert sorted(
        (name, node.id if isinstance(node, ast.Name) else node.attr)
        for name, roots in trees.items()
        for root in roots
        for node in ast.walk(root)
        if (isinstance(node, ast.Name) and node.id in fillers)
        or (isinstance(node, ast.Attribute) and node.attr in fillers)
    ) == [("_reform_coverage_smoke_consumer", "us_reform_coverage_smoke_gate")]
    # That consumer is reached only as one of the scoring plan's consumers,
    # which the plan runs before export recording requests only, building no
    # reform (test_us_post_export_scoring.py::
    # test_recording_the_smoke_plan_builds_no_reform_and_needs_no_engine).
    # The consumers run for real only at certification. A new build function
    # that names _post_export_consumers fails here until it is read: if it
    # only lists the consumers (their names, say) and calls none, add it to
    # the set below.
    assert named_by("_reform_coverage_smoke_consumer") == {"_post_export_consumers"}
    assert named_by("_post_export_consumers") == {"_record_post_export_scoring_plan"}
    real_scorers = {
        "_score_post_export_consumer",
        "_open_post_export_scorer",
        "_HouseholdBatchedPostExportScorer",
        "_BatchedPostExportReform",
    }
    assert real_scorers <= definitions.keys()
    assert real_scorers & reached == set()


def test_main_export_statements_leave_only_the_matrix_shape_and_nonzero_count(
    builder,
) -> None:
    """After ``_main``'s drop statements, each constraint matrix is replaced by
    its shape and nonzero count, and the target surface is unchanged."""
    from microcosm.calibrate import calibrate_l0_refit

    for full_pool in (True, False):
        target_frame, targets = _small_calibration_problem()
        result = (
            calibrate(target_frame, targets, epochs=3, mass="conserve", seed=0)
            if full_pool
            else calibrate_l0_refit(
                target_frame,
                targets,
                epochs=5,
                refit_epochs=5,
                target_records=20,
                seed=0,
            )
        )
        expected_surface = builder.target_surface_payload(result)
        matrices = [result.problem.matrix]
        if not full_pool:
            matrices.append(result.selection.problem.matrix)
        matrix_references = [weakref.ref(matrix) for matrix in matrices]
        del matrices
        ladder_outcome = builder.ExactKLadderCalibration(
            result=result,
            support=np.arange(len(result.weights)),
            selected_inclusion_probabilities=np.ones(len(result.weights)),
            selection_receipt={},
            refit_baseline_diagnostics={},
        )
        main = _main_function(builder)
        statements = [ast.unparse(node) for node in main.body]
        start = statements.index("result = without_constraint_matrix(result)")
        end = next(
            index
            for index, node in enumerate(main.body)
            if index > start
            and isinstance(node, ast.If)
            and ast.unparse(node.test)
            == "isinstance(ladder_outcome, ExactKLadderCalibration)"
        )
        namespace = {
            **vars(builder),
            "result": result,
            "ladder_outcome": ladder_outcome,
        }
        del result, ladder_outcome
        _execute(
            main.body[start : end + 1], namespace, "<main constraint-matrix statements>"
        )
        gc.collect()
        assert [reference() for reference in matrix_references] == [None] * len(
            matrix_references
        )
        cleaned = namespace["result"]
        assert isinstance(cleaned.problem.matrix, DroppedConstraintMatrix)
        if not full_pool:
            assert isinstance(cleaned.selection.problem.matrix, DroppedConstraintMatrix)
        assert namespace["ladder_outcome"].result is cleaned
        assert builder.target_surface_payload(cleaned) == expected_surface


@pytest.mark.parametrize("full_pool", [True, False])
def test_dropping_the_constraint_matrix_leaves_the_written_calibration_unchanged(
    builder, tmp_path, full_pool
) -> None:
    """Writing from a result without its matrices raises nothing and gives the
    same calibration NPZ arrays, diagnostics payload, target surface and
    in-sample fit. Of these, only the target surface reads the matrix (its
    shape and nonzero count); the rest show that no reader needs it."""
    from microcosm.calibrate import (
        calibrate_l0_refit,
        diagnostics_payload,
        without_constraint_matrix,
    )

    target_frame, targets = _small_calibration_problem()
    result = (
        calibrate(target_frame, targets, epochs=3, mass="conserve", seed=0)
        if full_pool
        else calibrate_l0_refit(
            target_frame, targets, epochs=5, refit_epochs=5, target_records=20, seed=0
        )
    )
    registry = TargetRegistry(
        [
            TargetSpec(
                name="x_total@2024",
                entity="household",
                measure="x",
                value=1.0,
                source="fixture",
                family="fixture",
            )
        ],
        country="us",
    )
    dropped = without_constraint_matrix(result)

    builder._write_npz(tmp_path / "original.npz", result=result, registry=registry)
    builder._write_npz(tmp_path / "dropped.npz", result=dropped, registry=registry)
    with (
        np.load(tmp_path / "original.npz", allow_pickle=True) as original,
        np.load(tmp_path / "dropped.npz", allow_pickle=True) as without_matrix,
    ):
        assert original.files == without_matrix.files
        for name in original.files:
            assert original[name].dtype == without_matrix[name].dtype, name
            np.testing.assert_array_equal(original[name], without_matrix[name])
    assert json.dumps(
        diagnostics_payload(dropped), sort_keys=True, allow_nan=False
    ) == json.dumps(diagnostics_payload(result), sort_keys=True, allow_nan=False)
    assert builder.target_surface_payload(dropped) == builder.target_surface_payload(
        result
    )
    assert builder._in_sample_estimates(dropped) == builder._in_sample_estimates(result)
    assert builder._in_sample_targets(dropped) == builder._in_sample_targets(result)


def test_dropping_the_constraint_matrix_leaves_the_release_diagnostics_unchanged(
    builder, small_frame, tmp_path
) -> None:
    """The release's calibration_diagnostics.json, written the way _main writes
    it, is byte-identical with and without the constraint matrix."""
    from microcosm.calibrate import (
        CalibrationHierarchy,
        HierarchyCategory,
        HierarchyGeography,
        HierarchyNode,
        without_constraint_matrix,
    )

    registry = TargetRegistry(
        (
            TargetSpec(
                name="income",
                entity="person",
                measure="income",
                value=500_000.0,
                source="fixture",
                hierarchy=CalibrationHierarchy(
                    provider=HierarchyNode("irs_soi", "IRS Statistics of Income"),
                    category=HierarchyCategory("irs_soi.income", "Income", "irs_soi"),
                    geography=HierarchyGeography("0400000US06", "California", "state"),
                    dimensions=(),
                    target=HierarchyNode("income", "Income"),
                ),
            ),
        ),
        country="us",
    )
    result = calibrate(small_frame, registry.to_target_set(), epochs=3, seed=0)
    passing_gate = builder.GateResult(
        name="passing", passed=True, details={"checked": True}
    )
    written = {}
    for label, calibrated in (
        ("original", result),
        ("dropped", without_constraint_matrix(result)),
    ):
        release_dir = tmp_path / label
        release_dir.mkdir()
        outcome = builder._write_release_calibration_diagnostics(
            result=calibrated,
            target_surface=builder.target_surface_payload(calibrated),
            release_dir=release_dir,
            registry=registry,
            base_dataset_sha256="0" * 64,
            compilation={"dropped_target_names": []},
            target_profile_gate=passing_gate,
            health_input_gate=passing_gate,
            base_population_gate=passing_gate,
            support_value_repairs={},
            audit_export_targets=False,
            gate_failures=[],
            default_dataset={"method": "dense_no_l0", "final_loss": result.final_loss},
        )
        assert outcome.status == "available", outcome
        written[label] = (release_dir / "calibration_diagnostics.json").read_bytes()
    assert written["dropped"] == written["original"]
