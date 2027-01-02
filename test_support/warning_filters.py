"""Library calls that end with the process's warning filters emptied.

``warnings.filters`` is one list for the whole process. Each thread that runs
scikit-learn's or quantile-forest's code saves it, changes it and puts it back,
and threads that overlap can leave it empty.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable, Iterable

import pytest


def empty_the_warning_filters_after(
    monkeypatch: pytest.MonkeyPatch, *methods: tuple[type, Iterable[str]]
) -> list[str]:
    """Make each named method of each class end with the filters emptied.

    Returns a list that receives the name of each method as it is called.
    """
    calls: list[str] = []

    def emptying_the_filters(library_call: Callable) -> Callable:
        @functools.wraps(library_call)
        def call(*arguments, **options):
            result = library_call(*arguments, **options)
            warnings.resetwarnings()
            calls.append(library_call.__name__)
            return result

        return call

    for library_class, names in methods:
        for name in names:
            original = getattr(library_class, name)
            monkeypatch.setattr(library_class, name, emptying_the_filters(original))
    return calls
