"""Extract reward calls from an LLM reply.

The LLM answers with a code block of calls such as
``set_joint_fraction_reward("drawer", 0.5, weight=5)``.  Nothing is executed:
the code is parsed with ``ast``, every statement must be a call to a plain
name, and every argument must be a literal (``ast.literal_eval``).  Which
names are allowed, and what their arguments mean, is up to the task
(``rloc/llm/tasks.py``).
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

_FENCE = re.compile(r"```[ \t]*(?:python|py)?[ \t]*\n(.*?)```", re.DOTALL)


class ParseError(ValueError):
    """The reply does not contain a block of literal function calls."""


@dataclass
class RawCall:
    name: str
    args: tuple = ()
    kwargs: dict = field(default_factory=dict)

    def __str__(self) -> str:
        parts = [repr(a) for a in self.args] + [f"{k}={v!r}" for k, v in self.kwargs.items()]
        return f"{self.name}({', '.join(parts)})"


def code_block(text: str) -> str:
    """The last fenced code block of ``text``, or the whole text if it has none."""
    blocks = _FENCE.findall(text)
    return blocks[-1] if blocks else text


def parse_calls(text: str) -> list[RawCall]:
    """Calls in the last code block of an LLM reply, in order.  Raises ParseError."""
    src = code_block(text).strip()
    if not src:
        raise ParseError("the reply contains no reward calls")
    try:
        tree = ast.parse(src, mode="exec")
    except SyntaxError as e:
        raise ParseError(f"not valid Python: {e.msg} (line {e.lineno})") from None
    calls = []
    for stmt in tree.body:
        if not (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call)):
            raise ParseError(f"only function calls are allowed, got: {ast.unparse(stmt)}")
        call = stmt.value
        if not isinstance(call.func, ast.Name):
            raise ParseError(f"call a function by its plain name, got: {ast.unparse(call.func)}")
        if any(kw.arg is None for kw in call.keywords):
            raise ParseError(f"**kwargs are not allowed: {ast.unparse(call)}")
        try:
            args = tuple(ast.literal_eval(a) for a in call.args)
            kwargs = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
        except (ValueError, TypeError, SyntaxError, RecursionError):
            raise ParseError(f"arguments must be literal values: {ast.unparse(call)}") from None
        calls.append(RawCall(call.func.id, args, kwargs))
    if not calls:
        raise ParseError("the reply contains no reward calls")
    return calls
