"""Check a pin registry's entries for the pooled years without importing it.

``check_registry_pins.py REGISTRY ENTRY FIELD YEAR=SHA256...`` reads a module's
source bytes on stdin and finds its top-level assignment to ``REGISTRY``. It
reads the registry only in the shapes the pin modules use, each entry an
``ENTRY(...)`` call with keyword arguments and a literal ``income_year`` and
``FIELD``:

- a dict display keyed by literal years, ``{2025: ENTRY(...), ...}``;
- a comprehension keyed by each entry's own year over a tuple or list of
  entries, ``{e.income_year: e for e in (ENTRY(...), ...)}``, with no ``if``
  clause;
- either one wrapped in ``MappingProxyType(...)`` or
  ``types.MappingProxyType(...)``.

It prints one line per problem and exits 3 when a ``YEAR`` has no readable
entry, has more than one, or pins a digest other than ``SHA256``. It also exits
3 when the registry has another shape, an entry passes positional or unpacked
arguments or a non-literal year or digest, a key differs from its entry's
``income_year``, or another statement may rebind or change ``REGISTRY``:

- a module-level binding of the name: assignment, ``del``, ``for``, ``with``,
  ``def``, ``class``, ``except ... as``, a ``match`` capture or an import;
- a star import, or ``global`` or ``:=`` naming it anywhere (a ``:=`` in a
  module-level decorator, default or comprehension binds the module's name);
- an augmented assignment to the name anywhere: it reads the name first, and
  in a class body that read can find the module's registry, which
  ``REGISTRY |= {...}`` then changes in place;
- an item or attribute store or ``del`` into an expression that names the
  registry anywhere, such as ``REGISTRY.get(2025).__dict__["sha256"] = ...``
  or ``(REGISTRY if x else {})[2025].__dict__["sha256"] = ...``, or into an
  attribute with the registry's name. The index of the item stored into or
  deleted goes to the target's ``__setitem__`` or ``__delitem__`` as an
  argument, and an augmented store first reads the item with
  ``__getitem__``. The checker trusts these as it trusts any call's
  arguments, so the index may name the registry (``seen[REGISTRY[2025]] =
  1``), but an index further in counts (``labels[REGISTRY[2025].year]["x"] =
  1``), because an item can be the registry itself;
- a call whose callee names the registry anywhere, such as
  ``REGISTRY[2025]()`` or ``next(iter(REGISTRY.values())).__dict__.update()``,
  except ``get``, ``keys``, ``values``, ``items`` and ``copy`` called on the
  registry's bare name, and any method of the new dict ``REGISTRY.copy()``
  returns, which changes that dict at most (``REGISTRY.copy().popitem()``),
  where the name is the module's registry (see below).
  Python calls a decorator with what it decorates, a class's metaclass to
  build the class, and a raised exception or cause that is a class, so each
  of those that names the registry counts as a callee too
  (``@REGISTRY.update``, ``raise REGISTRY[2025]``). A metaclass is the value
  of ``metaclass=``, the last ``"metaclass"`` value of a ``**`` dict display
  with string keys, or all of any other ``**`` unpacking. A raise of a call
  whose callee does not name the registry, such as ``raise
  ValueError(f"... {sorted(REGISTRY)}")``, counts only as that call.

An attribute with the registry's name names it, as in
``sys.modules[__name__].REGISTRY.clear()``. ``len(REGISTRY)`` does not, since
the builtin returns an integer (``@lru_cache(maxsize=len(REGISTRY))``
passes), unless the ``len`` the call finds may be another:

- a scope the call looks ``len`` up in binds or deletes it: its own, an
  enclosing function's or the module's. ``global len`` in a function sends
  its lookups and bindings, and the lookups of functions inside it that do
  not bind ``len``, to the module's;
- the call runs in a class body's own scope, unless the body declares
  ``global len``: that scope reads the body's namespace first, which the
  metaclass's ``__prepare__`` may have filled and the body itself may fill
  through ``locals()``;
- the module stores or deletes an attribute named ``len`` anywhere, on any
  object, since the object may be ``builtins`` (``builtins.len = ...``, but
  also ``notes.len = 3``; an annotation with no value stores nothing);
- a type parameter is named ``len``, since the checker does not model
  type-parameter scopes;
- the source names ``__builtins__`` anywhere, since a function takes its
  builtins from that name when it is defined.

A ``len`` bound in another function, or in a class body the call does not
run in, leaves the call to the builtin. The checker does not work out which
expressions yield the registry or an entry. A view, an iterator, a
conditional, an operator, a container, a lambda or a call built from the
registry counts the same as the registry itself once it is written into or
called through.

It trusts an entry's class as it trusts ``ENTRY(...)``. Python runs methods
that class defines on any use of an entry other than calling it: reading its
items or attributes, iterating over it, comparing, hashing or formatting it,
using it with an operator, entering it in a ``with`` statement, naming it as
a class base (``__mro_entries__``), or assigning it in a class body
(``__set_name__``). The checker does not read that class, so it accepts
these, although a class whose ``__getitem__``, ``__enter__``,
``__mro_entries__`` or ``__set_name__`` changes the entry would move its
pin. The pin modules' entry classes are frozen dataclasses.

A name bound inside a function, a class body, a lambda or a comprehension is
local to it, and ``nonlocal`` names a function's variable, so none of these
binds the registry. A class body's own read reads the body's namespace
first: its metaclass may have filled it, the body may fill it through
``locals()``, and a name the body binds holds there only once that binding
runs. So where the registry's name finds a function's, lambda's or
comprehension's binding, or is a class body's own read, it may not be the
registry, and the read methods and a copy's methods are not exempt on it:
``def reset(REGISTRY): REGISTRY.copy().clear()`` counts, since the
argument's ``copy`` may return the registry. Nor are they exempt anywhere
when a type parameter takes the registry's name, since the checker does not
model type-parameter scopes. An annotation with no value stores nothing
(``REGISTRY[2025].sha256: str``) and binds nothing at module level; inside a
function the checker counts ``len: int`` as making ``len`` local, as Python
does, and ``(len): int`` too, which Python does not. Stores and calls,
decorators and raises included, count in every scope, though: one naming the
registry counts even where a function binds that name for itself, and a
method call on anything reached through the registry counts even when it only
reads, such as ``REGISTRY[2025].sha256.upper()``, because the checker cannot
tell a read from a write. Each refused form could hide which entry a pooled
year resolves to.

It also exits 3 when a read of the registry may run on import before the
module binds it: in an earlier top-level statement, including a class body
and a function's decorators, defaults and annotations there; in the
registry's own value; or in a target its statement stores into before the
registry's name (``seen[len(REGISTRY)] = REGISTRY = {...}``). Such a read
raises ``NameError`` and stops the import, which fails the build loudly
rather than moving a pin, so this check is a best effort. A read in a
function's or lambda's body, which runs only when called, does not count,
nor does one whose name a function, lambda or comprehension binds. A class
body's own read does count, since it finds the module's name until the body
binds its own. The walk is static, so it also counts a read Python may skip:
one in a branch that does not run, in a ``try`` that catches ``NameError``,
in a generator expression's body, in an annotation that Python 3.14 or
``from __future__ import annotations`` defers, or through an attribute with
the registry's name on another object. Such a refusal costs an edit. A
function that reads the registry and is called before the module binds it
is not followed.

What it promises, within the trust and limits stated here: a source it
accepts, if it imports, runs with each pooled year resolving to the entry
the source shows. Every exemption from a refusal (the builtin ``len``, the
read methods, the methods of a bare copy, the index stored into, an
annotation with no value) is one Python cannot use to change the registry,
except through code the checker trusts or does not follow as stated: the
index goes to the target's ``__setitem__`` or ``__delitem__``, and a
namespace written through an object can put another object under a name. A
refusal may be of code that changes nothing, such as ``notes.len = 3`` or a
read-only method call through an entry: that costs an edit, never a wrong
pin.

It exits 4 when Python reports a syntax or encoding error compiling the
source: a broken file, syntax newer than the running Python, a NUL byte and
an unknown encoding look the same. A resource failure while compiling, such
as the parser's stack overflowing on deeply nested source, is not one: the
checker fails (exit 1), and route_a.sh blocks on that too. It exits 2 on a
usage error, including a repeated ``YEAR`` or one of more than four digits.
Any other non-zero exit is the checker failing. Problem lines escape every
character outside printable ASCII, so each problem prints as one line.

It decodes the source as Python would (a byte-order mark or a coding line
included) and reads that source, not the imported registry. It trusts that
``ENTRY(income_year=Y, FIELD=X)`` builds an entry whose ``income_year`` is
``Y`` and whose ``FIELD`` is ``X``, and that ``MappingProxyType``, bare or
as ``types.MappingProxyType``, is the standard one. It does not follow the
registry through an alias (a name bound to it, an entry, a view or an
iterator), a name or attribute given as a string (``getattr``,
``setattr``), ``exec`` or another module. Nor does it follow a namespace
written through an object rather than bound by a statement: ``globals()``,
``locals()`` and ``vars()`` (``globals()["REGISTRY"] = ...``,
``globals().update(...)``), a frame's ``f_locals`` or a trace function, or a
function rebuilt by ``types.FunctionType`` with globals of its own. A name
written that way can make a lookup the checker reads as the module's
registry, or as the builtin ``len``, find another object. Nor does it follow
code Python hands the registry or an entry to as an argument, written or
implicit:

- a call whose callee does not name it (``object.__setattr__(entry, ...)``);
- the other operand of an operator or comparison: ``REGISTRY == other`` and
  ``REGISTRY | other`` call ``other.__eq__`` or ``other.__ror__`` with the
  registry, or with the dict behind a ``MappingProxyType``;
- a container's ``__contains__`` (``entry in container``);
- a class pattern's ``__instancecheck__`` (``match REGISTRY: case Ready():``).

The same limits hold for ``len``: one rebound through a name given as a
string or a keyword or written through a namespace (``globals()["len"] =
f``, ``setattr(builtins, "len", f)``, ``vars(builtins).update(len=f)``,
``locals().update(len=f)`` at module level, a function rebuilt by
``types.FunctionType`` with globals of its own), through ``exec`` or in
another module is still taken for the builtin. A change made any of these
ways still reaches the base. The base compares each ASEC CLI digest with the
registry's entry for its year when there is one. It refuses an
education-archive year that the registry does not pin, and it checks the
bytes it reads against a digest. The checker runs under route_a.sh's
``PYTHON``, which may be the system ``python3`` (3.9 on macOS), so it uses
nothing newer.

``route_a.sh``'s build-commit check used to search each registry's text for
the digests, so a digest left in a comment, under another year or outside the
registry passed it, and the mismatch could reach the base. The base refuses
an education-archive year its registry does not pin, but compares an ASEC CLI
digest only with an entry the registry has. Parsing the registry closes that
gap (round-1 review of microcosm#1559, Subfleet job
20261109-141302-pr1559-review-r1).
"""

from __future__ import annotations

import ast
import sys
import warnings
from collections.abc import Collection, Iterator, Sequence

USAGE = "usage: check_registry_pins.py REGISTRY ENTRY FIELD YEAR=SHA256..."
#: Exit status for a registry that does not pin each pooled year.
PROBLEMS = 3
#: Exit status for a source the running Python reports a syntax or encoding
#: error in.
UNPARSED = 4
#: Methods that only read a mapping; a call to any other method of the
#: registry may change it.
_READ_ONLY_METHODS = frozenset({"copy", "get", "items", "keys", "values"})
#: Most digits a ``YEAR`` argument may have.
_YEAR_DIGITS = 4
#: Nodes whose own names are local: a name bound inside one does not rebind
#: the module's.
_SCOPES = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Lambda,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


class UnreadableRegistryError(Exception):
    """The registry's value has a shape whose entries cannot be read."""


class UnparsedSourceError(Exception):
    """Python reports a syntax or encoding error in the source."""


def _called_name(node: ast.expr) -> str | None:
    """The callee's name when it is a bare name, as the pin modules call it."""

    return node.id if isinstance(node, ast.Name) else None


def _is_len_of(node: ast.AST, registry: str) -> bool:
    """Whether ``node`` is ``len(registry)``, with the bare name only."""

    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "len"
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.Name)
        and node.args[0].id == registry
    )


def _mentions(
    node: ast.AST, registry: str, builtin_lens: Collection[int] = frozenset()
) -> bool:
    """Whether ``registry``'s name appears anywhere in ``node``.

    Any expression can carry the registry or an entry to where it is written
    or called, as ``(registry if x else {})[2025]`` or
    ``next(iter(registry.values()))`` does, so the checker does not model
    which ones do: it refuses the name anywhere in a write's target or a call's
    callee. An attribute with the name counts, since a module object, such as
    ``sys.modules[__name__]``, holds the registry as one. A
    ``len(registry)`` call whose id is in ``builtin_lens`` does not count: the
    builtin returns an integer, which reaches neither the registry nor an
    entry.
    """

    stack: list[ast.AST] = [node]
    while stack:
        child = stack.pop()
        if id(child) in builtin_lens:
            continue
        if (isinstance(child, ast.Name) and child.id == registry) or (
            isinstance(child, ast.Attribute) and child.attr == registry
        ):
            return True
        stack.extend(ast.iter_child_nodes(child))
    return False


class _Scope:
    """A namespace Python looks names up in, and the watched names it binds."""

    __slots__ = ("kind", "parent", "binds", "global_names")

    def __init__(self, kind: str, parent: _Scope | None) -> None:
        # "module", "class", "function" or "comprehension".
        self.kind = kind
        self.parent = parent
        # The watched names this scope binds, and those that ``global`` sends
        # to the module.
        self.binds: set[str] = set()
        self.global_names: set[str] = set()

    def binding_scope(self) -> _Scope:
        """Where a ``:=`` here binds: the nearest scope not a comprehension."""

        scope = self
        while scope.kind == "comprehension" and scope.parent is not None:
            scope = scope.parent
        return scope

    def finds(self, name: str) -> str:
        """Where a read of ``name`` here may find it.

        Python looks in this scope, then in each enclosing scope that is not
        a class body (a class body's names reach only that body), the
        module's last, then the builtins. A scope that declares ``global
        name``, or encloses this one as a function that does, sends the
        lookup straight to the module. ``"module"`` means the lookup reaches
        the module's namespace, and ``"local"`` that a function, lambda or
        comprehension binds the name. ``"prepared"`` means the lookup is a
        class body's own: it reads the body's namespace first, which the
        metaclass's ``__prepare__`` may have filled and the body itself may
        fill through ``locals()``, and falls back to the module's until the
        body's own binding of the name runs. So it may find the module's
        object or another.
        """

        if self.kind == "module" or name in self.global_names:
            return "module"
        if self.kind == "class":
            return "prepared"
        if name in self.binds:
            return "local"
        scope = self.parent
        while scope is not None and scope.kind != "module":
            if scope.kind != "class":
                if name in scope.global_names:
                    return "module"
                if name in scope.binds:
                    return "local"
            scope = scope.parent
        return "module"


def _mark_bindings(
    node: ast.AST, scope: _Scope, bare: set[int], names: Collection[str]
) -> None:
    """Mark each of ``names`` that ``node`` binds in the scope it binds it in.

    ``bare`` holds the ids of annotation targets with no value: one binds
    nothing at module or class level but makes the name local in a function.
    """

    if isinstance(node, ast.Name):
        if (
            node.id in names
            and not isinstance(node.ctx, ast.Load)
            and (id(node) not in bare or scope.kind == "function")
        ):
            scope.binds.add(node.id)
    elif isinstance(node, ast.NamedExpr):
        if isinstance(node.target, ast.Name) and node.target.id in names:
            scope.binding_scope().binds.add(node.target.id)
    elif isinstance(node, ast.ExceptHandler):
        if node.name in names:
            scope.binds.add(node.name)
    elif isinstance(node, (ast.Import, ast.ImportFrom)):
        for alias in node.names:
            if alias.name == "*":
                scope.binds.update(names)
            elif (alias.asname or alias.name.split(".")[0]) in names:
                scope.binds.add(alias.asname or alias.name.split(".")[0])
    elif isinstance(node, ast.Global):
        # The declaration binds nothing; a store it redirects does (see
        # :func:`_resolve`).
        scope.global_names.update(name for name in node.names if name in names)
    # Match patterns arrived in 3.10; read them by name so 3.9 still runs.
    elif type(node).__name__ in ("MatchAs", "MatchStar"):
        if getattr(node, "name", None) in names:
            scope.binds.add(node.name)
    elif type(node).__name__ == "MatchMapping":
        if getattr(node, "rest", None) in names:
            scope.binds.add(node.rest)


def _identifiers(node: ast.AST) -> set[str]:
    """The identifiers ``node`` itself carries, in any context."""

    names: set[str] = set()
    for field in ("id", "attr", "name", "asname", "arg", "rest", "module"):
        value = getattr(node, field, None)
        if isinstance(value, str):
            names.add(value)
    for field in ("names", "kwd_attrs"):
        values = getattr(node, field, None)
        if isinstance(values, list):
            names.update(value for value in values if isinstance(value, str))
    return names


_TYPE_PARAMETERS = ("TypeVar", "ParamSpec", "TypeVarTuple")


class _Resolution:
    """Which reads of the registry, and which ``len(registry)`` calls, are
    the module's and the builtin's (see :func:`_resolve`)."""

    __slots__ = ("builtin_lens", "module_names", "reads")

    def __init__(
        self,
        builtin_lens: set[int],
        module_names: set[int],
        reads: list[tuple[ast.Name, str]],
    ) -> None:
        self.builtin_lens = builtin_lens
        self.module_names = module_names
        # Each Name node of the registry with where its lookup may end (see
        # :meth:`_Scope.finds`).
        self.reads = reads


def _resolve(tree: ast.Module, registry: str) -> _Resolution:
    """Resolve the registry's name and ``len`` through Python's scopes.

    ``module_names`` holds the ids of the registry's Name nodes whose lookup
    finds the module's registry: no scope it looks in binds the name, and it
    is not a class body's own lookup (see :meth:`_Scope.finds`). It is empty
    when a type parameter takes the registry's name, since the checker does
    not model type-parameter scopes.

    ``builtin_lens`` holds the ids of the ``len(registry)`` calls that call
    the builtin ``len``, which returns an integer whatever its argument is.
    A call does when no scope it looks ``len`` up in binds the name, the
    lookup is not a class body's own, and the module stores or deletes no
    attribute named ``len`` anywhere, which could be ``builtins.len`` (an
    annotation with no value stores nothing), names no type parameter
    ``len`` and never names ``__builtins__``.

    ``global name`` sends a scope's own bindings of the name to the module;
    the declaration alone binds nothing. A decorator, default, annotation,
    base or class keyword runs in the scope around its function or class, as
    does a comprehension's first iterable; the rest of a function, class body
    or comprehension runs in its own scope.
    """

    watched = {"len", registry}
    every = list(ast.walk(tree))
    bare = {
        id(node.target)
        for node in every
        if isinstance(node, ast.AnnAssign) and node.value is None
    }
    named = set().union(*(_identifiers(node) for node in every))
    len_moves = "__builtins__" in named
    registry_typed = False
    for node in every:
        if type(node).__name__ in _TYPE_PARAMETERS:
            # A type parameter binds in a scope of its own, which this walk
            # does not model, so one named after a watched name counts
            # everywhere.
            if getattr(node, "name", None) == "len":
                len_moves = True
            if getattr(node, "name", None) == registry:
                registry_typed = True
        elif (
            isinstance(node, ast.Attribute)
            and node.attr == "len"
            and not isinstance(node.ctx, ast.Load)
            # An annotation with no value stores nothing.
            and id(node) not in bare
        ):
            len_moves = True
    module = _Scope("module", None)
    scopes = [module]
    calls: list[tuple[ast.Call, _Scope]] = []
    names: list[tuple[ast.Name, _Scope]] = []
    work: list[tuple[ast.AST, _Scope]] = [(tree, module)]
    while work:
        node, scope = work.pop()
        _mark_bindings(node, scope, bare, watched)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            inner = _Scope("function", scope)
            scopes.append(inner)
            arguments = node.args
            outside: list[ast.AST] = [
                *getattr(node, "decorator_list", []),
                *arguments.defaults,
                *(default for default in arguments.kw_defaults if default is not None),
                *getattr(node, "type_params", []),
            ]
            for argument in (
                *arguments.posonlyargs,
                *arguments.args,
                *arguments.kwonlyargs,
                arguments.vararg,
                arguments.kwarg,
            ):
                if argument is None:
                    continue
                if argument.arg in watched:
                    inner.binds.add(argument.arg)
                if argument.annotation is not None:
                    outside.append(argument.annotation)
            if isinstance(node, ast.Lambda):
                body: list[ast.AST] = [node.body]
            else:
                body = list(node.body)
                if node.returns is not None:
                    outside.append(node.returns)
                if node.name in watched:
                    scope.binds.add(node.name)
            work.extend((part, scope) for part in outside)
            work.extend((part, inner) for part in body)
            continue
        if isinstance(node, ast.ClassDef):
            inner = _Scope("class", scope)
            scopes.append(inner)
            if node.name in watched:
                scope.binds.add(node.name)
            work.extend(
                (part, scope)
                for part in (
                    *node.decorator_list,
                    *node.bases,
                    *node.keywords,
                    *getattr(node, "type_params", []),
                )
            )
            work.extend((part, inner) for part in node.body)
            continue
        if isinstance(
            node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
        ):
            inner = _Scope("comprehension", scope)
            scopes.append(inner)
            first, *rest = node.generators
            work.append((first.iter, scope))
            work.append((first.target, inner))
            work.extend((condition, inner) for condition in first.ifs)
            work.extend((generator, inner) for generator in rest)
            if isinstance(node, ast.DictComp):
                work.extend(((node.key, inner), (node.value, inner)))
            else:
                work.append((node.elt, inner))
            continue
        if isinstance(node, ast.Name) and node.id == registry:
            names.append((node, scope))
        if isinstance(node, ast.Call) and _is_len_of(node, registry):
            calls.append((node, scope))
        work.extend((child, scope) for child in ast.iter_child_nodes(node))
    # A scope that declares a name global and binds it binds the module's.
    for scope in scopes:
        module.binds.update(scope.global_names & scope.binds)
    reads = [(node, scope.finds(registry)) for node, scope in names]
    module_names = (
        set()
        if registry_typed
        else {id(node) for node, where in reads if where == "module"}
    )
    builtin_lens = (
        set()
        if len_moves
        else {
            id(call)
            for call, scope in calls
            if scope.finds("len") == "module" and "len" not in module.binds
        }
    )
    return _Resolution(builtin_lens, module_names, reads)


def _metaclass_values(keyword: ast.keyword) -> list[ast.expr]:
    """What a class keyword may pass as the class's metaclass.

    ``metaclass=`` passes its value. A ``**`` unpacking of a dict display
    whose keys are all string literals passes only its last ``"metaclass"``
    value, as the display keeps the last value of a repeated key: the other
    keys go to the bases' ``__init_subclass__`` as arguments, which the
    checker trusts. Any other unpacking may pass one, so all of it counts.
    """

    if keyword.arg is not None:
        return [keyword.value] if keyword.arg == "metaclass" else []
    value = keyword.value
    if isinstance(value, ast.Dict):
        literal: dict[str, ast.expr] = {}
        # No zip(strict=): the checker keeps to Python 3.9.
        for index, key in enumerate(value.keys):
            if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
                return [value]
            literal[key.value] = value.values[index]
        return [literal["metaclass"]] if "metaclass" in literal else []
    return [value]


def _implicit_callees(
    node: ast.AST, registry: str, builtin_lens: Collection[int] = frozenset()
) -> list[ast.expr]:
    """What Python may call at a statement with no call in the source.

    It calls each decorator with what it decorates, and a class's metaclass
    to build the class (see :func:`_metaclass_values`). A ``raise`` calls its
    exception or cause
    when that is a class, so each counts unless it is a call whose callee
    does not name the registry (``builtin_lens`` as in :func:`_mentions`):
    ``ValueError(...)`` returns the exception raised, and the call's own
    callee is checked as any call's is.
    """

    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return list(node.decorator_list)
    if isinstance(node, ast.ClassDef):
        return list(node.decorator_list) + [
            value for keyword in node.keywords for value in _metaclass_values(keyword)
        ]
    if isinstance(node, ast.Raise):
        return [
            part
            for part in (node.exc, node.cause)
            if part is not None
            and not (
                isinstance(part, ast.Call)
                and not _mentions(part.func, registry, builtin_lens)
            )
        ]
    return []


def _number(value: int) -> str:
    """``value`` in decimal, or in hexadecimal past Python's digit limit.

    From 3.11, Python refuses to write an integer of more than 4,300 decimal
    digits, which a hexadecimal literal key can have.
    """

    try:
        return str(value)
    except ValueError:
        return hex(value)


def _module_level(tree: ast.Module) -> Iterator[ast.AST]:
    """Each node whose name bindings bind at module level.

    A function, class or lambda node itself binds at the level it sits at;
    what it holds does not. The parts of those nodes that Python evaluates at
    module level (decorators, defaults, bases) can bind a name only with
    ``:=``, which :func:`_changes_anywhere` refuses wherever it is.
    """

    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, _SCOPES):
            stack.extend(ast.iter_child_nodes(node))


def _binds_registry(node: ast.AST, registry: str, exempt: set[int]) -> bool:
    """Whether ``node``, at module level, binds ``registry``."""

    if isinstance(node, ast.Name):
        return (
            node.id == registry
            and not isinstance(node.ctx, ast.Load)
            and id(node) not in exempt
        )
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name == registry
    if isinstance(node, ast.ExceptHandler):
        return node.name == registry
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return any(
            (alias.asname or alias.name.split(".")[0]) == registry
            for alias in node.names
        )
    # Match patterns arrived in 3.10; read them by name so 3.9 still runs.
    kind = type(node).__name__
    if kind in ("MatchAs", "MatchStar"):
        return getattr(node, "name", None) == registry
    if kind == "MatchMapping":
        return getattr(node, "rest", None) == registry
    return False


def _is_bare_copy(node: ast.AST, registry: str) -> bool:
    """Whether ``node`` is ``registry.copy()``, which returns a new dict."""

    return (
        isinstance(node, ast.Call)
        and not node.args
        and not node.keywords
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "copy"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == registry
    )


def _changes_anywhere(
    node: ast.AST,
    registry: str,
    unstored: set[int],
    builtin_lens: Collection[int] = frozenset(),
    module_names: Collection[int] = frozenset(),
) -> bool:
    """Whether ``node``, at any level, may rebind or change ``registry``.

    ``unstored`` holds the ids of the targets of annotations with no value,
    which Python reads but does not store into. ``builtin_lens`` holds the
    ``len(registry)`` calls that call the builtin (see :func:`_mentions`).
    ``module_names`` holds the registry's Name nodes that find the module's
    registry (see :func:`_resolve`): only on those are the read methods and
    a copy's methods exempt, since the name bound anywhere else may be any
    object, whose ``copy`` may return the registry itself.
    """

    if isinstance(node, ast.Global):
        return registry in node.names
    if isinstance(node, ast.AugAssign):
        # It reads the name before it stores, and a class body's read can
        # find the module's registry, which ``|=`` then changes in place.
        return isinstance(node.target, ast.Name) and node.target.id == registry
    if isinstance(node, ast.NamedExpr):
        # := in a comprehension binds in the enclosing scope, which may be
        # the module's.
        return isinstance(node.target, ast.Name) and node.target.id == registry
    if isinstance(node, ast.ImportFrom):
        return any(alias.name == "*" for alias in node.names)
    if isinstance(node, (ast.Subscript, ast.Attribute)):
        # A store or del into whatever an expression naming the registry
        # yields, or into an attribute with its name. The index of the item
        # stored into goes to the target's __setitem__ as an argument, which
        # the checker trusts as it trusts any call's, so it may name it; an
        # index inside node.value counts, since an item can be the registry
        # itself.
        return (
            not isinstance(node.ctx, ast.Load)
            and id(node) not in unstored
            and (
                _mentions(node.value, registry, builtin_lens)
                or (isinstance(node, ast.Attribute) and node.attr == registry)
            )
        )
    if isinstance(node, ast.Call):
        callee = node.func
        if (
            isinstance(callee, ast.Attribute)
            and isinstance(callee.value, ast.Name)
            and callee.value.id == registry
        ):
            return (
                callee.attr not in _READ_ONLY_METHODS
                or id(callee.value) not in module_names
            )
        # A method of the new dict that the module's registry.copy() returns
        # changes that dict at most; what the method returns is checked where
        # it is used.
        if (
            isinstance(callee, ast.Attribute)
            and _is_bare_copy(callee.value, registry)
            and id(callee.value.func.value) in module_names
        ):
            return False
        # The arguments are outside the callee, so a call that receives the
        # registry or an entry is not refused (see the module docstring).
        return _mentions(callee, registry, builtin_lens)
    return False


def _registry_assignment(tree: ast.Module, registry: str) -> ast.stmt | None:
    """The module's last top-level statement that assigns ``registry`` a value."""

    found = None
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            targets = statement.targets
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            targets = [statement.target]
        else:
            continue
        if any(
            isinstance(target, ast.Name) and target.id == registry for target in targets
        ):
            found = statement
    return found


def _other_writes(
    tree: ast.Module, registry: str, assignment: ast.stmt, resolution: _Resolution
) -> list[str]:
    """One problem per line that may rebind or change ``registry``.

    ``assignment``'s own binding of the name is not one, but the expressions
    in it are checked like any others.
    """

    exempt = {
        id(target)
        for target in getattr(
            assignment, "targets", [getattr(assignment, "target", None)]
        )
    }
    # An annotation with no value binds nothing and stores nothing. Its
    # target's parts are still read, so they are still walked.
    unstored = {
        id(node.target)
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign) and node.value is None
    }
    exempt |= unstored
    lines = {
        node.lineno
        for node in _module_level(tree)
        if _binds_registry(node, registry, exempt)
    }
    builtin_lens = resolution.builtin_lens
    for node in ast.walk(tree):
        if _changes_anywhere(
            node, registry, unstored, builtin_lens, resolution.module_names
        ):
            lines.add(node.lineno)
        # A decorator, metaclass or raised class naming the registry is a
        # callee that does, reported at its own line.
        lines.update(
            callee.lineno
            for callee in _implicit_callees(node, registry, builtin_lens)
            if _mentions(callee, registry, builtin_lens)
        )
    return [
        f"{registry} may be rebound or changed at line {line}, so one "
        "statement does not show what it holds"
        for line in sorted(lines)
    ]


def _evaluated_before(
    tree: ast.Module, registry: str, assignment: ast.stmt
) -> list[ast.AST]:
    """The nodes Python may evaluate on import before the registry is bound.

    That is every top-level statement before the first one that binds the
    registry at module level and, when that one is ``assignment``, its value
    and the targets it stores into before the registry's name, left to
    right (Python evaluates an annotation after the store). A function's or
    lambda's body runs only when called, so it is left out; its decorators,
    defaults and annotations run where it is defined. The walk is static, so
    it keeps parts Python may skip: a branch that does not run, a generator
    expression's body, an annotation Python defers.
    """

    # An annotation with no value binds nothing.
    bare = {
        id(node.target)
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign) and node.value is None
    }
    first = next(
        index
        for index, statement in enumerate(tree.body)
        if statement is assignment
        or any(
            _binds_registry(node, registry, bare) for node in _module_level(statement)
        )
    )
    stack: list[ast.AST] = list(tree.body[:first])
    if tree.body[first] is assignment and assignment.value is not None:
        stack.append(assignment.value)
        # ``seen[len(REGISTRY)] = REGISTRY = {...}`` stores into seen first.
        for target in getattr(assignment, "targets", []):
            if isinstance(target, ast.Name) and target.id == registry:
                break
            stack.append(target)
    found: list[ast.AST] = []
    while stack:
        node = stack.pop()
        found.append(node)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            arguments = node.args
            stack.extend(
                [
                    *getattr(node, "decorator_list", []),
                    *arguments.defaults,
                    *(value for value in arguments.kw_defaults if value is not None),
                    *(
                        argument.annotation
                        for argument in (
                            *arguments.posonlyargs,
                            *arguments.args,
                            *arguments.kwonlyargs,
                            arguments.vararg,
                            arguments.kwarg,
                        )
                        if argument is not None and argument.annotation is not None
                    ),
                    *getattr(node, "type_params", []),
                ]
            )
            if getattr(node, "returns", None) is not None:
                stack.append(node.returns)
            continue
        stack.extend(ast.iter_child_nodes(node))
    return found


def _early_reads(
    tree: ast.Module, registry: str, assignment: ast.stmt, resolution: _Resolution
) -> list[str]:
    """One problem per line that may read ``registry`` before it is bound.

    Python raises ``NameError`` there on import unless the read is skipped
    or caught, so the module may never run to its pins. A read whose name a
    function, lambda or comprehension binds does not count. A class body's
    own read does, since it finds the module's name until the body binds its
    own, and so does an attribute with the registry's name on any object.
    """

    where = {id(node): found for node, found in resolution.reads}
    lines = {
        node.lineno
        for node in _evaluated_before(tree, registry, assignment)
        if (
            isinstance(node, ast.Name)
            and node.id == registry
            and isinstance(node.ctx, ast.Load)
            and where.get(id(node)) != "local"
        )
        or (
            isinstance(node, ast.Attribute)
            and node.attr == registry
            and isinstance(node.ctx, ast.Load)
        )
    }
    return [
        f"{registry} is read at line {line}, before the module binds it, so "
        "importing the module may stop there"
        for line in sorted(lines)
    ]


def _is_mapping_proxy(node: ast.expr) -> bool:
    """Whether ``node`` is ``MappingProxyType`` or ``types.MappingProxyType``."""

    return _called_name(node) == "MappingProxyType" or (
        isinstance(node, ast.Attribute)
        and node.attr == "MappingProxyType"
        and isinstance(node.value, ast.Name)
        and node.value.id == "types"
    )


def _is_entry(node: ast.expr, entry: str) -> bool:
    return isinstance(node, ast.Call) and _called_name(node.func) == entry


def _entries(
    value: ast.expr, registry: str, entry: str
) -> list[tuple[ast.Call, ast.expr | None]]:
    """Each ``entry`` call in ``value`` with its literal key, if it has one.

    Raises :class:`UnreadableRegistryError` for any other shape.
    """

    if (
        isinstance(value, ast.Call)
        and _is_mapping_proxy(value.func)
        and len(value.args) == 1
        and not value.keywords
    ):
        value = value.args[0]
    if isinstance(value, ast.Dict):
        problems, entries, seen = [], [], set()
        for index, key in enumerate(value.keys):
            item = value.values[index]
            line = item.lineno
            if key is None:
                problems.append(f"{registry} unpacks another mapping at line {line}")
            elif not (isinstance(key, ast.Constant) and type(key.value) is int):
                problems.append(
                    f"{registry}'s key at line {line} is not a literal year"
                )
            elif key.value in seen:
                problems.append(
                    f"{registry} has key {_number(key.value)} twice (line {line})"
                )
            elif not _is_entry(item, entry):
                problems.append(
                    f"{registry}'s value at line {line} is not a {entry}(...) call"
                )
            else:
                seen.add(key.value)
                entries.append((item, key))
        if problems:
            raise UnreadableRegistryError(problems)
        return entries
    if isinstance(value, ast.DictComp):
        (generator, *more) = value.generators
        target = generator.target
        if not (
            not more
            and not generator.ifs
            and not generator.is_async
            and isinstance(target, ast.Name)
            and isinstance(value.value, ast.Name)
            and value.value.id == target.id
            and isinstance(value.key, ast.Attribute)
            and value.key.attr == "income_year"
            and isinstance(value.key.value, ast.Name)
            and value.key.value.id == target.id
            and isinstance(generator.iter, (ast.Tuple, ast.List))
            and all(_is_entry(item, entry) for item in generator.iter.elts)
        ):
            raise UnreadableRegistryError(
                [
                    f"{registry}'s comprehension at line {value.lineno} is not "
                    f"{{e.income_year: e for e in ({entry}(...), ...)}} with no "
                    "if clause, so its entries cannot be read from its source"
                ]
            )
        return [(item, None) for item in generator.iter.elts]
    raise UnreadableRegistryError(
        [
            f"{registry} at line {value.lineno} is not a dict display or "
            f"comprehension of {entry}(...) calls, so its entries cannot be read "
            "from its source"
        ]
    )


def _parse(source: str | bytes) -> ast.Module:
    """Parse ``source`` as Python would compile it.

    Raises :class:`UnparsedSourceError` when Python reports a syntax or
    encoding error. A resource failure, such as ``MemoryError``, propagates.
    ``ast.parse`` alone accepts some source that ``compile`` refuses, such as
    a repeated keyword argument or a ``return`` outside a function.
    """

    try:
        with warnings.catch_warnings():
            # A SyntaxWarning in the module is not a registry problem.
            warnings.simplefilter("ignore")
            compile(source, "<registry>", "exec", dont_inherit=True)
            return ast.parse(source)
    # Python 3.9 raises ValueError for a NUL byte; later versions raise
    # SyntaxError.
    except (SyntaxError, ValueError, LookupError) as error:
        # An encoding error reports line 0 or none.
        if isinstance(error, SyntaxError) and error.lineno:
            raise UnparsedSourceError(f"{error.msg}, line {error.lineno}") from None
        raise UnparsedSourceError(str(error)) from None


def registry_pins(
    source: str | bytes, registry: str, entry: str, field: str
) -> tuple[dict[int, list[str]], list[str]]:
    """Return each income year's pinned ``field`` values and the problems.

    The first item maps an income year to the ``field`` of every ``entry`` call
    in the registry with that ``income_year``. The second lists what could not
    be read. Raises :class:`UnparsedSourceError` when Python reports a syntax
    or encoding error in the source, ``LookupError`` when it assigns no
    ``registry`` and :class:`UnreadableRegistryError` when the registry has
    another shape.
    """

    tree = _parse(source)
    assignment = _registry_assignment(tree, registry)
    if assignment is None:
        raise LookupError(f"defines no module-level {registry}")
    resolution = _resolve(tree, registry)
    problems = _other_writes(tree, registry, assignment, resolution)
    problems += _early_reads(tree, registry, assignment, resolution)
    # Unlike a read, a bare del in a class body cannot fall back to the
    # module when the class namespace lacks the name.
    class_deletes = {
        node.lineno
        for node, where in resolution.reads
        if where == "prepared" and isinstance(node.ctx, ast.Del)
    }
    problems.extend(
        f"Class body deletes {registry} at line {line}, "
        "so importing the module may stop there"
        for line in sorted(class_deletes)
    )
    try:
        entries = _entries(assignment.value, registry, entry)
    except UnreadableRegistryError as error:
        raise UnreadableRegistryError(problems + error.args[0]) from None
    pins: dict[int, list[str]] = {}
    for call, key in entries:
        where = f"{registry}'s {entry} at line {call.lineno}"
        if call.args or any(keyword.arg is None for keyword in call.keywords):
            problems.append(
                f"{where} passes positional or unpacked arguments; this check "
                "reads keywords only"
            )
            continue
        arguments = {keyword.arg: keyword.value for keyword in call.keywords}
        year = arguments.get("income_year")
        digest = arguments.get(field)
        if not (
            isinstance(year, ast.Constant)
            and type(year.value) is int
            and isinstance(digest, ast.Constant)
            and isinstance(digest.value, str)
        ):
            problems.append(f"{where} has no literal income_year and {field}")
            continue
        if key is not None and key.value != year.value:
            problems.append(
                f"{where} is keyed {_number(key.value)} but has income_year "
                f"{_number(year.value)}"
            )
        pins.setdefault(year.value, []).append(digest.value)
    return pins, problems


def pooled_year_problems(
    pins: dict[int, list[str]], registry: str, wanted: dict[int, str]
) -> list[str]:
    """One problem per pooled year whose entry is missing, repeated or wrong."""

    problems = []
    for year, digest in wanted.items():
        found = pins.get(year, [])
        if not found:
            problems.append(
                f"{registry} has no readable income_year {year} entry pinning {digest}"
            )
        elif len(found) > 1:
            problems.append(
                f"{registry} has {len(found)} income_year {year} entries "
                f"({', '.join(found)}), not one pinning {digest}"
            )
        elif found[0] != digest:
            problems.append(f"{registry}[{year}] pins {found[0]}, not {digest}")
    return problems


def _one_line(text: str) -> str:
    """``text`` with each character outside printable ASCII escaped."""

    return "".join(
        character
        if " " <= character <= "~"
        else character.encode("unicode_escape").decode("ascii")
        for character in text
    )


def main(argv: Sequence[str]) -> int:
    if len(argv) < 4:
        print(USAGE, file=sys.stderr)
        return 2
    registry, entry, field, *pairs = argv
    wanted: dict[int, str] = {}
    for pair in pairs:
        year, separator, digest = pair.partition("=")
        # Income years have four digits; a longer string is a usage error
        # before int() sees it, which refuses over 4,300 digits from 3.11.
        if not (
            separator
            and year.isascii()
            and year.isdigit()
            and len(year) <= _YEAR_DIGITS
            and digest
            and int(year) not in wanted
        ):
            print(USAGE, file=sys.stderr)
            return 2
        wanted[int(year)] = digest
    try:
        pins, problems = registry_pins(sys.stdin.buffer.read(), registry, entry, field)
    except UnparsedSourceError as error:
        version = ".".join(str(part) for part in sys.version_info[:3])
        print(
            _one_line(
                f"does not parse under Python {version} ({error.args[0]}): a "
                "broken file, or syntax newer than this Python"
            )
        )
        return UNPARSED
    except LookupError as error:
        problems = [error.args[0]]
    except UnreadableRegistryError as error:
        problems = error.args[0]
    else:
        problems += pooled_year_problems(pins, registry, wanted)
    for problem in problems:
        print(_one_line(problem))
    return PROBLEMS if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
