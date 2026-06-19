"""Segment-safe path matching prototype.

Safety is represented by segment type:
- PathSegment is always safe.
- UnsafePathSegment may contain encoded, traversal, or otherwise unusual values.

Safe expressions only match PathSegment values. Unsafe expressions only match
UnsafePathSegment values. This keeps exceptional matching policy visible at both
the parser boundary and the expression boundary.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import re
from urllib.parse import unquote, unquote_to_bytes


MAX_PERCENT_DECODE_PASSES = 16

_SAFE = "safe"
_UNSAFE = "unsafe"
_PERCENT_ENCODING = re.compile(r"%[0-9a-fA-F]{2}")
_MALFORMED_PERCENT = re.compile(r"%(?![0-9a-fA-F]{2})")


class PathPolicyError(ValueError):
    """Raised when a path violates the selected parsing policy."""


class _SegmentChecks:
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
        return _is_safe_segment_value(self.value)

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class PathSegment(_SegmentChecks):
    value: str

    def __post_init__(self) -> None:
        _require_safe_segment_value(self.value)

    def __repr__(self) -> str:
        return f"PathSegment({self.value!r})"


@dataclass(frozen=True)
class UnsafePathSegment(_SegmentChecks):
    value: str

    def __repr__(self) -> str:
        return f"UnsafePathSegment({self.value!r})"


Segment = PathSegment | UnsafePathSegment


class Expression:
    mode: str

    def match(self, segments: tuple[Segment, ...], start: int) -> set[int]:
        raise NotImplementedError

    def __or__(self, other: object) -> "Expression":
        return Choice((self, _coerce_expression(other, mode=self.mode)), mode=self.mode)

    def __bool__(self) -> bool:
        raise TypeError("path expressions use '|' for alternatives, not boolean 'or'")


@dataclass(frozen=True)
class Literal(Expression):
    value: str
    mode: str = _SAFE

    def __post_init__(self) -> None:
        _require_mode(self.mode)
        if self.mode == _SAFE:
            _require_safe_segment_value(self.value)

    def match(self, segments: tuple[Segment, ...], start: int) -> set[int]:
        if start >= len(segments):
            return set()
        if type(segments[start]) is not _segment_type(self.mode):
            return set()
        if segments[start].value == self.value:
            return {start + 1}
        return set()

    def __repr__(self) -> str:
        name = "segment" if self.mode == _SAFE else "unsafe_segment"
        return f"{name}({self.value!r})"


@dataclass(frozen=True)
class AnySegment(Expression):
    mode: str = _SAFE

    def __post_init__(self) -> None:
        _require_mode(self.mode)

    def match(self, segments: tuple[Segment, ...], start: int) -> set[int]:
        if start >= len(segments):
            return set()
        if type(segments[start]) is not _segment_type(self.mode):
            return set()
        return {start + 1}

    def __repr__(self) -> str:
        return "any_segment()" if self.mode == _SAFE else "unsafe_any_segment()"


@dataclass(frozen=True)
class SequenceExpression(Expression):
    parts: tuple[Expression, ...]
    mode: str = _SAFE

    def __post_init__(self) -> None:
        _require_mode(self.mode)
        _require_expression_modes(self.parts, self.mode)

    def match(self, segments: tuple[Segment, ...], start: int) -> set[int]:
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
        name = "tree" if self.mode == _SAFE else "unsafe_tree"
        return f"{name}({', '.join(repr(part) for part in self.parts)})"


@dataclass(frozen=True)
class Choice(Expression):
    alternatives: tuple[Expression, ...]
    mode: str = _SAFE

    def __post_init__(self) -> None:
        _require_mode(self.mode)
        _require_expression_modes(self.alternatives, self.mode)

    def match(self, segments: tuple[Segment, ...], start: int) -> set[int]:
        positions: set[int] = set()
        for alternative in self.alternatives:
            positions.update(alternative.match(segments, start))
        return positions

    def __or__(self, other: object) -> Expression:
        return Choice((*self.alternatives, _coerce_expression(other, mode=self.mode)), mode=self.mode)

    def __repr__(self) -> str:
        return " | ".join(repr(alternative) for alternative in self.alternatives)


@dataclass(frozen=True)
class Subtree(Expression):
    exclusions: tuple[Expression, ...] = ()
    mode: str = _SAFE

    def __post_init__(self) -> None:
        _require_mode(self.mode)
        _require_expression_modes(self.exclusions, self.mode)

    def match(self, segments: tuple[Segment, ...], start: int) -> set[int]:
        positions = {start}
        for end in range(start + 1, len(segments) + 1):
            if type(segments[end - 1]) is not _segment_type(self.mode):
                break
            consumed = segments[start:end]
            if not self._is_excluded(consumed):
                positions.add(end)
        return positions

    def __sub__(self, other: object) -> "Subtree":
        return Subtree((*self.exclusions, _coerce_expression(other, mode=self.mode)), mode=self.mode)

    def _is_excluded(self, consumed: tuple[Segment, ...]) -> bool:
        if not consumed:
            return False
        return any(_matches_prefix(exclusion, consumed) for exclusion in self.exclusions)

    def __repr__(self) -> str:
        name = "subtree()" if self.mode == _SAFE else "unsafe_subtree()"
        if not self.exclusions:
            return name
        exclusions = " - ".join(repr(exclusion) for exclusion in self.exclusions)
        return f"{name} - {exclusions}"


def segment(*values: object) -> Expression:
    return _segment(values, mode=_SAFE)


def unsafe_segment(*values: object) -> Expression:
    return _segment(values, mode=_UNSAFE)


def any_segment() -> Expression:
    return AnySegment()


def unsafe_any_segment() -> Expression:
    return AnySegment(mode=_UNSAFE)


def subtree() -> Subtree:
    return Subtree()


def unsafe_subtree() -> Subtree:
    return Subtree(mode=_UNSAFE)


def tree(*parts: object) -> Expression:
    return _tree(parts, mode=_SAFE)


def unsafe_tree(*parts: object) -> Expression:
    return _tree(parts, mode=_UNSAFE)


def tree_expression(segments: object) -> Expression:
    return tree(*(segment(segment_.value) for segment_ in _coerce_path(segments, mode=_SAFE)))


def unsafe_tree_expression(segments: object) -> Expression:
    return unsafe_tree(
        *(unsafe_segment(segment_.value) for segment_ in _coerce_path(segments, mode=_UNSAFE))
    )


def match_path(expression: object, path: object) -> bool:
    """Return True when expression matches the whole parsed path.

    Safe expressions require PathSegment paths. Unsafe expressions require
    UnsafePathSegment paths. The prototype originally had the parameters in the
    opposite order, so a path first and expression second still works.
    """

    if isinstance(path, Expression) and not isinstance(expression, Expression):
        expression, path = path, expression

    if isinstance(expression, Expression):
        path_expression = expression
    else:
        path_expression = _coerce_expression(expression, mode=_SAFE)
    path_segments = _coerce_path(path, mode=path_expression.mode)
    end_positions = path_expression.match(path_segments, 0)
    return len(path_segments) in end_positions


def parse_path(path: object, *, percent_decoding: str = "none") -> tuple[PathSegment, ...]:
    if not isinstance(path, str):
        return _coerce_path(path, mode=_SAFE)
    decoded = _decode_path(path, percent_decoding=percent_decoding, strict=True)
    return tuple(PathSegment(part) for part in decoded.split("/") if part)


def unsafe_parse_path(
    path: object, *, percent_decoding: str = "none"
) -> tuple[UnsafePathSegment, ...]:
    if not isinstance(path, str):
        return _coerce_path(path, mode=_UNSAFE)
    decoded = _decode_path(path, percent_decoding=percent_decoding, strict=False)
    return tuple(UnsafePathSegment(part) for part in decoded.split("/") if part)


def unsafe_urldecode(path: str, times: int = 1) -> str:
    if times < 0:
        raise ValueError("times must be non-negative")

    decoded = path
    for _ in range(times):
        decoded = unquote(decoded)
    return decoded


def normalize(path: object) -> tuple[PathSegment, ...]:
    normalized: list[Segment] = []
    for part in _coerce_any_path(path):
        if part.value == ".":
            continue
        if part.value == "..":
            if normalized and normalized[-1].value != "..":
                normalized.pop()
            else:
                normalized.append(part)
            continue
        normalized.append(part)

    return tuple(PathSegment(part.value) for part in normalized)


def assert_true(value: object) -> None:
    assert value is True


def assert_false(value: object) -> None:
    assert value is False


def explore() -> None:
    # Safe parsing produces PathSegment values only.
    assert parse_path("files/private/passwords.txt") == (
        PathSegment("files"),
        PathSegment("private"),
        PathSegment("passwords.txt"),
    )
    assert unsafe_parse_path("files/private%2Fpasswords.txt", percent_decoding="none") == (
        UnsafePathSegment("files"),
        UnsafePathSegment("private%2Fpasswords.txt"),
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

    # Unsafe values are rejected before they can become PathSegment values.
    try:
        parse_path("files/private%2Fpasswords.txt")
    except PathPolicyError:
        pass
    else:
        raise AssertionError("safe parsing should reject percent-encoded segments")

    try:
        parse_path("files/../passwords.txt")
    except PathPolicyError:
        pass
    else:
        raise AssertionError("safe parsing should reject traversal segments")

    # Safe expressions require PathSegment paths.
    expr = tree(segment("files"), segment("private"), segment("passwords.txt"))
    assert_true(match_path(expr, parse_path("files/private/passwords.txt")))
    assert_true(match_path(expr, parse_path("files/private%2Fpasswords.txt", percent_decoding="all")))

    # Normalization is explicit and returns a safe PathSegment path when possible.
    expr = tree(segment("files"), subtree())
    normalized = normalize(unsafe_parse_path("/files/private/../passwords.txt"))
    assert_true(match_path(expr, normalized))

    # Unsafe APIs require UnsafePathSegment paths.
    expr = unsafe_tree(unsafe_segment("files"), unsafe_segment("private%2Fpasswords.txt"))
    assert_true(match_path(expr, unsafe_parse_path("files/private%2Fpasswords.txt")))

    expr = unsafe_tree(unsafe_segment("files"), unsafe_subtree())
    assert_true(match_path(expr, unsafe_parse_path("files/../passwords.txt")))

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


def _segment(values: tuple[object, ...], *, mode: str) -> Expression:
    if not values:
        raise ValueError("segment() needs at least one value")
    literals = tuple(Literal(_coerce_literal_value(value, mode=mode), mode=mode) for value in values)
    if len(literals) == 1:
        return literals[0]
    return SequenceExpression(literals, mode=mode)


def _tree(parts: Iterable[object], *, mode: str) -> Expression:
    return SequenceExpression(tuple(_coerce_expression(part, mode=mode) for part in parts), mode=mode)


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


def _matches_prefix(expression: Expression, segments: tuple[Segment, ...]) -> bool:
    return any(end > 0 for end in expression.match(segments, 0))


def _coerce_expression(value: object, *, mode: str) -> Expression:
    _require_mode(mode)
    if isinstance(value, Expression):
        if value.mode != mode:
            raise TypeError("cannot mix safe and unsafe path expressions")
        return value
    if isinstance(value, (str, PathSegment, UnsafePathSegment)):
        return _segment((value,), mode=mode)
    if isinstance(value, Iterable):
        return _tree(value, mode=mode)
    raise TypeError(f"cannot turn {value!r} into a path expression")


def _coerce_path(path: object, *, mode: str) -> tuple[Segment, ...]:
    _require_mode(mode)
    if isinstance(path, str):
        if mode == _UNSAFE:
            raise TypeError("unsafe expressions require unsafe_parse_path()")
        return parse_path(path)

    segment_type = _segment_type(mode)
    if type(path) is segment_type:
        return (path,)
    if isinstance(path, Iterable):
        segments = tuple(path)
        if all(type(segment_) is segment_type for segment_ in segments):
            return segments
        name = segment_type.__name__
        raise TypeError(f"{mode} expressions require {name} paths")
    raise TypeError(f"cannot turn {path!r} into path segments")


def _coerce_any_path(path: object) -> tuple[Segment, ...]:
    if isinstance(path, str):
        return unsafe_parse_path(path)
    if type(path) in {PathSegment, UnsafePathSegment}:
        return (path,)
    if isinstance(path, Iterable):
        segments = tuple(path)
        if all(type(segment_) in {PathSegment, UnsafePathSegment} for segment_ in segments):
            return segments
    raise TypeError("path must contain PathSegment or UnsafePathSegment values")


def _coerce_literal_value(value: object, *, mode: str) -> str:
    if mode == _SAFE and isinstance(value, UnsafePathSegment):
        raise TypeError("safe expressions require PathSegment literals")
    if mode == _UNSAFE and isinstance(value, PathSegment):
        raise TypeError("unsafe expressions require UnsafePathSegment literals")
    return _segment_value(value)


def _segment_value(value: object) -> str:
    if isinstance(value, (PathSegment, UnsafePathSegment)):
        return value.value
    return str(value)


def _require_mode(mode: str) -> None:
    if mode not in {_SAFE, _UNSAFE}:
        raise ValueError(f"unknown path expression mode {mode!r}")


def _require_expression_modes(expressions: Iterable[Expression], mode: str) -> None:
    for expression in expressions:
        if expression.mode != mode:
            raise TypeError("cannot mix safe and unsafe path expressions")


def _segment_type(mode: str) -> type[Segment]:
    return PathSegment if mode == _SAFE else UnsafePathSegment


def _is_safe_segment_value(value: str) -> bool:
    return (
        value != ""
        and "%" not in value
        and value not in {".", ".."}
        and not _has_control_character(value)
    )


def _require_safe_segment_value(value: str) -> None:
    if not _is_safe_segment_value(value):
        raise PathPolicyError(f"unsafe path segment {value!r}; use UnsafePathSegment explicitly")


def _has_control_character(value: str) -> bool:
    return any(ord(character) < 0x20 or ord(character) == 0x7F for character in value)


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
    "UnsafePathSegment",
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
    "unsafe_tree",
    "unsafe_tree_expression",
    "unsafe_urldecode",
]
