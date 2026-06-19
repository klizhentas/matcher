"""Segment-safe path matching prototype.

The matcher intentionally works on parsed path segments. Percent-decoding and
normalization are explicit steps so callers can choose the order that is safe
for their input.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable
from urllib.parse import unquote


_PERCENT_ENCODING = re.compile(r"%[0-9a-fA-F]{2}")


@dataclass(frozen=True)
class PathSegment:
    value: str

    @property
    def has_percent_encoding(self) -> bool:
        return _PERCENT_ENCODING.search(self.value) is not None

    def __str__(self) -> str:
        return self.value

    def __repr__(self) -> str:
        return f"segment({self.value!r})"


class Expression:
    def match(self, segments: tuple[PathSegment, ...], start: int) -> set[int]:
        raise NotImplementedError

    def __or__(self, other: object) -> "Expression":
        return Choice((self, _coerce_expression(other)))

    def __bool__(self) -> bool:
        raise TypeError("path expressions use '|' for alternatives, not boolean 'or'")


@dataclass(frozen=True)
class Literal(Expression):
    value: str

    def match(self, segments: tuple[PathSegment, ...], start: int) -> set[int]:
        if start < len(segments) and segments[start].value == self.value:
            return {start + 1}
        return set()

    def __repr__(self) -> str:
        return f"segment({self.value!r})"


@dataclass(frozen=True)
class AnySegment(Expression):
    def match(self, segments: tuple[PathSegment, ...], start: int) -> set[int]:
        if start < len(segments) and not segments[start].has_percent_encoding:
            return {start + 1}
        return set()

    def __repr__(self) -> str:
        return "any_segment()"


@dataclass(frozen=True)
class SequenceExpression(Expression):
    parts: tuple[Expression, ...]

    def match(self, segments: tuple[PathSegment, ...], start: int) -> set[int]:
        positions = {start}
        for part in self.parts:
            next_positions: set[int] = set()
            for position in positions:
                next_positions.update(part.match(segments, position))
            positions = next_positions
            if not positions:
                break
        return positions

    def __repr__(self) -> str:
        return f"tree({', '.join(repr(part) for part in self.parts)})"


@dataclass(frozen=True)
class Choice(Expression):
    alternatives: tuple[Expression, ...]

    def match(self, segments: tuple[PathSegment, ...], start: int) -> set[int]:
        positions: set[int] = set()
        for alternative in self.alternatives:
            positions.update(alternative.match(segments, start))
        return positions

    def __or__(self, other: object) -> Expression:
        return Choice((*self.alternatives, _coerce_expression(other)))

    def __repr__(self) -> str:
        return " | ".join(repr(alternative) for alternative in self.alternatives)


@dataclass(frozen=True)
class Subtree(Expression):
    exclusions: tuple[Expression, ...] = ()

    def match(self, segments: tuple[PathSegment, ...], start: int) -> set[int]:
        positions = {start}
        for end in range(start + 1, len(segments) + 1):
            if segments[end - 1].has_percent_encoding:
                break
            consumed = segments[start:end]
            if not self._is_excluded(consumed):
                positions.add(end)
        return positions

    def __sub__(self, other: object) -> "Subtree":
        return Subtree((*self.exclusions, _coerce_expression(other)))

    def _is_excluded(self, consumed: tuple[PathSegment, ...]) -> bool:
        if not consumed:
            return False
        return any(_matches_prefix(exclusion, consumed) for exclusion in self.exclusions)

    def __repr__(self) -> str:
        if not self.exclusions:
            return "subtree()"
        exclusions = " - ".join(repr(exclusion) for exclusion in self.exclusions)
        return f"subtree() - {exclusions}"


def segment(*values: object) -> Expression:
    if not values:
        raise ValueError("segment() needs at least one value")
    literals = tuple(Literal(_segment_value(value)) for value in values)
    if len(literals) == 1:
        return literals[0]
    return SequenceExpression(literals)


def any_segment() -> Expression:
    return AnySegment()


def subtree() -> Subtree:
    return Subtree()


def tree(*parts: object) -> Expression:
    return SequenceExpression(tuple(_coerce_expression(part) for part in parts))


def tree_expression(segments: object) -> Expression:
    return tree(*(segment(segment_.value) for segment_ in _coerce_path(segments)))


def match_path(expression: object, path: object) -> bool:
    """Return True when expression matches the whole parsed path.

    The prototype originally had the parameters in the opposite order. If a
    parsed path is passed first and an expression second, this keeps working.
    """

    if isinstance(path, Expression) and not isinstance(expression, Expression):
        expression, path = path, expression

    path_segments = _coerce_path(path)
    end_positions = _coerce_expression(expression).match(path_segments, 0)
    return len(path_segments) in end_positions


def parse_path(path: object) -> tuple[PathSegment, ...]:
    if not isinstance(path, str):
        return _coerce_path(path)
    return tuple(PathSegment(part) for part in path.split("/") if part)


def urldecode(path: str, times: int = 1) -> str:
    if times < 0:
        raise ValueError("times must be non-negative")

    decoded = path
    for _ in range(times):
        decoded = unquote(decoded)
    return decoded


def normalize(path: object) -> object:
    normalized: list[PathSegment] = []
    for part in _coerce_path(path):
        if part.value == ".":
            continue
        if part.value == "..":
            if normalized and normalized[-1].value != "..":
                normalized.pop()
            else:
                normalized.append(part)
            continue
        normalized.append(part)

    if isinstance(path, str):
        return "/".join(part.value for part in normalized)
    return tuple(normalized)


def assert_true(value: object) -> None:
    assert value is True


def assert_false(value: object) -> None:
    assert value is False


def explore() -> None:
    # Decoding.
    assert parse_path("files/private/passwords.txt") == (
        PathSegment("files"),
        PathSegment("private"),
        PathSegment("passwords.txt"),
    )
    assert parse_path("files/private%2Fpasswords.txt") == (
        PathSegment("files"),
        PathSegment("private%2Fpasswords.txt"),
    )
    assert parse_path(urldecode("files/private%2Fpasswords.txt")) == (
        PathSegment("files"),
        PathSegment("private"),
        PathSegment("passwords.txt"),
    )
    assert parse_path(urldecode("files/private%252Fpasswords.txt")) == (
        PathSegment("files"),
        PathSegment("private%2Fpasswords.txt"),
    )
    assert parse_path(urldecode("files/private%252Fpasswords.txt", 2)) == (
        PathSegment("files"),
        PathSegment("private"),
        PathSegment("passwords.txt"),
    )

    # Normalizing and decoding.
    assert parse_path("/files/private%2F..%2Fpasswords.txt") == (
        PathSegment("files"),
        PathSegment("private%2F..%2Fpasswords.txt"),
    )
    assert parse_path(urldecode("/files/private%2F..%2Fpasswords.txt")) == (
        PathSegment("files"),
        PathSegment("private"),
        PathSegment(".."),
        PathSegment("passwords.txt"),
    )
    assert parse_path(normalize(urldecode("/files/private%2F..%2Fpasswords.txt"))) == (
        PathSegment("files"),
        PathSegment("passwords.txt"),
    )

    # The matcher works on paths that have been previously parsed.
    expr = tree(segment("files"), segment("private"), segment("passwords.txt"))
    path = parse_path("files/private/passwords.txt")
    assert_true(match_path(expr, path))

    # By default the encoded slash is not a segment separator.
    path = parse_path("files/private%2Fpasswords.txt")
    assert_false(match_path(expr, path))

    # But callers can decode first.
    path = parse_path(urldecode("files/private%2Fpasswords.txt"))
    assert_true(match_path(expr, path))

    # Safety: wildcards do not consume segments that still contain encoding.
    expr = tree(segment("files"), subtree())
    path = parse_path("files/private%2Fpasswords.txt")
    assert_false(match_path(expr, path))

    # Globs and exclusions.
    assert_true(match_path(tree(segment("files"), subtree()), parse_path("/files/private")))

    expr = tree(segment("files"), subtree() - segment("private"))
    assert_false(match_path(expr, parse_path("/files/private")))
    assert_false(match_path(expr, parse_path("/files/private/specific.txt")))
    assert_true(match_path(expr, parse_path("/files/public/specific.txt")))

    expr = tree(segment("files"), subtree() - segment("private", "specific.txt"))
    assert_false(match_path(expr, parse_path("/files/private/specific.txt")))
    assert_false(match_path(expr, parse_path("/files/private/specific.txt/more")))
    assert_true(match_path(expr, parse_path("/files/private/other.txt")))

    expr = tree(segment("files") | segment("folders"), subtree() - segment("private"))
    assert_true(match_path(expr, parse_path("/folders/public")))
    assert_false(match_path(expr, parse_path("/folders/private")))

    expr = tree(any_segment(), subtree() - segment("private"))
    assert_true(match_path(expr, parse_path("/files/public")))
    assert_false(match_path(expr, parse_path("/files/private")))


def _matches_prefix(expression: Expression, segments: tuple[PathSegment, ...]) -> bool:
    return any(end > 0 for end in expression.match(segments, 0))


def _coerce_expression(value: object) -> Expression:
    if isinstance(value, Expression):
        return value
    if isinstance(value, (str, PathSegment)):
        return segment(value)
    if isinstance(value, Iterable):
        return tree(*value)
    raise TypeError(f"cannot turn {value!r} into a path expression")


def _coerce_path(path: object) -> tuple[PathSegment, ...]:
    if isinstance(path, str):
        return parse_path(path)
    if isinstance(path, PathSegment):
        return (path,)
    if isinstance(path, Iterable):
        return tuple(PathSegment(_segment_value(part)) for part in path)
    raise TypeError(f"cannot turn {path!r} into path segments")


def _segment_value(value: object) -> str:
    if isinstance(value, PathSegment):
        return value.value
    return str(value)


__all__ = [
    "AnySegment",
    "Choice",
    "Expression",
    "Literal",
    "PathSegment",
    "SequenceExpression",
    "Subtree",
    "any_segment",
    "assert_false",
    "assert_true",
    "explore",
    "match_path",
    "normalize",
    "parse_path",
    "segment",
    "subtree",
    "tree",
    "tree_expression",
    "urldecode",
]
