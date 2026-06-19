"""Segment-safe path matching prototype.

Safe expressions only match safe segments:
- no percent signs
- no "." or ".." traversal components
- no ASCII control characters

Percent decoding is a parser policy, not an operation callers compose by hand.
The safe parser can either leave percent encodings alone or strictly decode all
of them. Cases that need encoded, traversal, or otherwise unusual segments must
use the explicit unsafe_* APIs.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import re
from urllib.parse import unquote, unquote_to_bytes


MAX_PERCENT_DECODE_PASSES = 16

_PERCENT_ENCODING = re.compile(r"%[0-9a-fA-F]{2}")
_MALFORMED_PERCENT = re.compile(r"%(?![0-9a-fA-F]{2})")


class PathPolicyError(ValueError):
    """Raised when a path violates the selected parsing policy."""


@dataclass(frozen=True)
class PathSegment:
    value: str

    @property
    def has_percent_encoding(self) -> bool:
        return _PERCENT_ENCODING.search(self.value) is not None

    @property
    def has_percent(self) -> bool:
        return "%" in self.value

    @property
    def is_traversal(self) -> bool:
        return self.value in {".", ".."}

    @property
    def has_control_character(self) -> bool:
        return any(ord(character) < 0x20 or ord(character) == 0x7F for character in self.value)

    @property
    def is_safe(self) -> bool:
        return (
            self.value != ""
            and not self.has_percent
            and not self.is_traversal
            and not self.has_control_character
        )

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
    safe: bool = True

    def __post_init__(self) -> None:
        if self.safe:
            _require_safe_literal(self.value)

    def match(self, segments: tuple[PathSegment, ...], start: int) -> set[int]:
        if start >= len(segments):
            return set()
        if self.safe and not segments[start].is_safe:
            return set()
        if segments[start].value == self.value:
            return {start + 1}
        return set()

    def __repr__(self) -> str:
        name = "segment" if self.safe else "unsafe_segment"
        return f"{name}({self.value!r})"


@dataclass(frozen=True)
class AnySegment(Expression):
    safe: bool = True

    def match(self, segments: tuple[PathSegment, ...], start: int) -> set[int]:
        if start >= len(segments):
            return set()
        if self.safe and not segments[start].is_safe:
            return set()
        return {start + 1}

    def __repr__(self) -> str:
        return "any_segment()" if self.safe else "unsafe_any_segment()"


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
    safe: bool = True

    def match(self, segments: tuple[PathSegment, ...], start: int) -> set[int]:
        positions = {start}
        for end in range(start + 1, len(segments) + 1):
            if self.safe and not segments[end - 1].is_safe:
                break
            consumed = segments[start:end]
            if not self._is_excluded(consumed):
                positions.add(end)
        return positions

    def __sub__(self, other: object) -> "Subtree":
        return Subtree((*self.exclusions, _coerce_expression(other)), safe=self.safe)

    def _is_excluded(self, consumed: tuple[PathSegment, ...]) -> bool:
        if not consumed:
            return False
        return any(_matches_prefix(exclusion, consumed) for exclusion in self.exclusions)

    def __repr__(self) -> str:
        name = "subtree()" if self.safe else "unsafe_subtree()"
        if not self.exclusions:
            return name
        exclusions = " - ".join(repr(exclusion) for exclusion in self.exclusions)
        return f"{name} - {exclusions}"


def segment(*values: object) -> Expression:
    return _segment(values, safe=True)


def unsafe_segment(*values: object) -> Expression:
    return _segment(values, safe=False)


def any_segment() -> Expression:
    return AnySegment()


def unsafe_any_segment() -> Expression:
    return AnySegment(safe=False)


def subtree() -> Subtree:
    return Subtree()


def unsafe_subtree() -> Subtree:
    return Subtree(safe=False)


def tree(*parts: object) -> Expression:
    return SequenceExpression(tuple(_coerce_expression(part) for part in parts))


def tree_expression(segments: object) -> Expression:
    return tree(*(segment(segment_.value) for segment_ in _coerce_path(segments)))


def unsafe_tree_expression(segments: object) -> Expression:
    return tree(*(unsafe_segment(segment_.value) for segment_ in _coerce_path(segments)))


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


def parse_path(path: object, *, percent_decoding: str = "none") -> tuple[PathSegment, ...]:
    if not isinstance(path, str):
        return _coerce_path(path)
    decoded = _decode_path(path, percent_decoding=percent_decoding, strict=True)
    return tuple(PathSegment(part) for part in decoded.split("/") if part)


def unsafe_parse_path(path: object, *, percent_decoding: str = "none") -> tuple[PathSegment, ...]:
    if not isinstance(path, str):
        return _coerce_path(path)
    decoded = _decode_path(path, percent_decoding=percent_decoding, strict=False)
    return tuple(PathSegment(part) for part in decoded.split("/") if part)


def unsafe_urldecode(path: str, times: int = 1) -> str:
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
    # Decoding is parser policy: either none or all.
    assert parse_path("files/private/passwords.txt") == (
        PathSegment("files"),
        PathSegment("private"),
        PathSegment("passwords.txt"),
    )
    assert parse_path("files/private%2Fpasswords.txt", percent_decoding="none") == (
        PathSegment("files"),
        PathSegment("private%2Fpasswords.txt"),
    )
    assert parse_path("files/private%2Fpasswords.txt", percent_decoding="all") == (
        PathSegment("files"),
        PathSegment("private"),
        PathSegment("passwords.txt"),
    )
    assert parse_path("files/private%252Fpasswords.txt", percent_decoding="all") == (
        PathSegment("files"),
        PathSegment("private"),
        PathSegment("passwords.txt"),
    )

    # Safe matching rejects encoded and unnormalized traversal segments.
    expr = tree(segment("files"), segment("private"), segment("passwords.txt"))
    assert_true(match_path(expr, parse_path("files/private/passwords.txt")))
    assert_false(match_path(expr, parse_path("files/private%2Fpasswords.txt")))
    assert_true(match_path(expr, parse_path("files/private%2Fpasswords.txt", percent_decoding="all")))

    expr = tree(segment("files"), subtree())
    assert_false(match_path(expr, parse_path("files/private%2Fpasswords.txt")))
    assert_false(match_path(expr, parse_path("files/../passwords.txt")))
    assert_false(match_path(expr, parse_path("/files/private%2F..%2Fpasswords.txt", percent_decoding="all")))

    # Normalization is explicit. Safe matching accepts the normalized result if
    # the remaining path contains no unsafe segment.
    normalized = normalize(unsafe_parse_path("/files/private/../passwords.txt"))
    assert_true(match_path(expr, normalized))

    # Unsafe APIs make exceptional policy visible in the expression.
    expr = tree(segment("files"), unsafe_segment("private%2Fpasswords.txt"))
    assert_true(match_path(expr, parse_path("files/private%2Fpasswords.txt")))

    expr = tree(segment("files"), unsafe_subtree())
    assert_true(match_path(expr, parse_path("files/../passwords.txt")))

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


def _segment(values: tuple[object, ...], *, safe: bool) -> Expression:
    if not values:
        raise ValueError("segment() needs at least one value")
    literals = tuple(Literal(_segment_value(value), safe=safe) for value in values)
    if len(literals) == 1:
        return literals[0]
    return SequenceExpression(literals)


def _decode_path(path: str, *, percent_decoding: str, strict: bool) -> str:
    if percent_decoding == "none":
        return path
    if percent_decoding != "all":
        raise ValueError('percent_decoding must be "none" or "all"')
    if strict:
        return _decode_all_percent_strict(path)
    return _decode_all_percent_unsafe(path)


def _decode_all_percent_strict(path: str) -> str:
    decoded = path
    for _ in range(MAX_PERCENT_DECODE_PASSES):
        _reject_malformed_percent(decoded)
        if not _PERCENT_ENCODING.search(decoded):
            return decoded
        try:
            decoded = unquote_to_bytes(decoded).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise PathPolicyError("percent decoding produced invalid UTF-8") from exc
    if _PERCENT_ENCODING.search(decoded):
        raise PathPolicyError("too many nested percent encodings")
    return decoded


def _decode_all_percent_unsafe(path: str) -> str:
    decoded = path
    for _ in range(MAX_PERCENT_DECODE_PASSES):
        if not _PERCENT_ENCODING.search(decoded):
            return decoded
        decoded = unquote(decoded)
    return decoded


def _reject_malformed_percent(path: str) -> None:
    if _MALFORMED_PERCENT.search(path):
        raise PathPolicyError("malformed percent encoding")


def _require_safe_literal(value: str) -> None:
    segment_ = PathSegment(value)
    if not segment_.is_safe:
        raise PathPolicyError(f"unsafe literal segment {value!r}; use unsafe_segment() explicitly")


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
    "MAX_PERCENT_DECODE_PASSES",
    "PathPolicyError",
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
    "unsafe_any_segment",
    "unsafe_parse_path",
    "unsafe_segment",
    "unsafe_subtree",
    "unsafe_tree_expression",
    "unsafe_urldecode",
]
