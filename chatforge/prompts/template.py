"""Lightweight prompt templating with ``{{ variable }}`` placeholders.

Deliberately dependency-free and safe: unknown variables raise a clear error
instead of silently rendering as empty strings, which helps catch prompt bugs.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Set

_VARIABLE = re.compile(r"{{\s*([A-Za-z_][A-Za-z0-9_.]*)\s*}}")


class TemplateError(ValueError):
    """Raised when a template references missing variables or is malformed."""


class PromptTemplate:
    """A reusable text template with named placeholders.

    Args:
        template: Template string containing ``{{ name }}`` placeholders.

    Example:
        >>> t = PromptTemplate("Translate {{ text }} to {{ language }}.")
        >>> t.format(text="hi", language="French")
        'Translate hi to French.'
    """

    def __init__(self, template: str) -> None:
        if not isinstance(template, str):
            raise TypeError("template must be a string")
        self.template = template

    @property
    def variables(self) -> Set[str]:
        """Names of all placeholders found in the template."""
        return set(_VARIABLE.findall(self.template))

    def format(self, **values: Any) -> str:
        """Render the template with ``values``.

        Raises:
            TemplateError: If any required placeholder has no value.
        """
        required = self.variables
        missing = sorted(required - set(values))
        if missing:
            raise TemplateError(f"Missing template variable(s): {', '.join(missing)}")
        return _VARIABLE.sub(lambda m: str(values[m.group(1)]), self.template)

    def safe_format(self, **values: Any) -> str:
        """Like :meth:`format` but leaves unknown placeholders untouched."""
        return _VARIABLE.sub(
            lambda m: str(values[m.group(1)]) if m.group(1) in values else m.group(0),
            self.template,
        )

    @classmethod
    def from_file(cls, path: str | Path) -> "PromptTemplate":
        """Load a template from a UTF-8 text file."""
        return cls(Path(path).read_text(encoding="utf-8"))

    def __repr__(self) -> str:
        preview = self.template[:40].replace("\n", " ")
        return f"PromptTemplate({preview!r})"
