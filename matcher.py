"""Segment-safe path matching prototype.

Safety is represented by segment type:
- PathSegment is always safe.
- TreePathSegment preserves an original URL segment that decoded into multiple
  safe path components.
- UnsafePathSegment may contain encoded, traversal, or otherwise unusual values.

Safe expressions match explicit safe segment shapes. Unsafe expressions only
match UnsafePathSegment values. This keeps exceptional matching policy visible
at both the parser boundary and the expression boundary.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
import re
from urllib.parse import quote, unquote, unquote_to_bytes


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
class TreePathSegment(_SegmentChecks):
    children: tuple[PathSegment, ...]

    def __post_init__(self) -> None:
        if not self.children:
            raise PathPolicyError("tree path segment must contain at least one child")
        for child in self.children:
            if type(child) is not PathSegment:
                raise TypeError("tree path segment children must be PathSegment values")

    @property
    def value(self) -> str:
        return "/".join(child.value for child in self.children)

    @property
    def encoded(self) -> str:
        return quote(self.value, safe="")

    @property
    def is_safe(self) -> bool:
        return True

    def __str__(self) -> str:
        return self.value

    def __repr__(self) -> str:
        return f"TreePathSegment({self.children!r})"


@dataclass(frozen=True)
class UnsafePathSegment(_SegmentChecks):
    value: str

    def __repr__(self) -> str:
        return f"UnsafePathSegment({self.value!r})"


Segment = PathSegment | TreePathSegment | UnsafePathSegment


@dataclass(frozen=True)
class Capture:
    segments: tuple[PathSegment, ...]
    encode: str = "path_segment"

    def __post_init__(self) -> None:
        if self.encode != "path_segment":
            raise ValueError('capture encode must be "path_segment"')
        if not self.segments:
            raise ValueError("capture must contain at least one segment")
        for segment_ in self.segments:
            if type(segment_) is not PathSegment:
                raise TypeError("captures require PathSegment values")

    @property
    def value(self) -> str:
        return "/".join(segment_.value for segment_ in self.segments)

    @property
    def encoded(self) -> str:
        return quote(self.value, safe="")


@dataclass(frozen=True)
class MatchResult:
    matched: bool
    captures: dict[str, Capture]


@dataclass(frozen=True)
class _MatchState:
    position: int
    captures: tuple[tuple[str, Capture], ...] = ()

    def advance(self, position: int) -> "_MatchState":
        return _MatchState(position, self.captures)

    def add_capture(self, name: str, capture: Capture, position: int) -> "_MatchState":
        if name in self.capture_map():
            raise ValueError(f"duplicate capture name {name!r}")
        return _MatchState(position, (*self.captures, (name, capture)))

    def capture_map(self) -> dict[str, Capture]:
        return dict(self.captures)


class Expression:
    mode: str

    def match(self, segments: tuple[Segment, ...], start: int) -> set[int]:
        return {state.position for state in self.match_states(segments, _MatchState(start))}

    def match_states(
        self, segments: tuple[Segment, ...], state: _MatchState
    ) -> tuple[_MatchState, ...]:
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
        return super().match(segments, start)

    def match_states(
        self, segments: tuple[Segment, ...], state: _MatchState
    ) -> tuple[_MatchState, ...]:
        if state.position >= len(segments):
            return ()
        if type(segments[state.position]) is not _segment_type(self.mode):
            return ()
        if segments[state.position].value == self.value:
            return (state.advance(state.position + 1),)
        return ()

    def __repr__(self) -> str:
        name = "segment" if self.mode == _SAFE else "unsafe_segment"
        return f"{name}({self.value!r})"


@dataclass(frozen=True)
class TreeLiteral(Expression):
    children: tuple[PathSegment, ...]
    mode: str = _SAFE

    def __post_init__(self) -> None:
        _require_mode(self.mode)
        if self.mode != _SAFE:
            raise ValueError("tree_segment only supports safe paths")
        TreePathSegment(self.children)

    def match(self, segments: tuple[Segment, ...], start: int) -> set[int]:
        return super().match(segments, start)

    def match_states(
        self, segments: tuple[Segment, ...], state: _MatchState
    ) -> tuple[_MatchState, ...]:
        if state.position >= len(segments):
            return ()
        current = segments[state.position]
        if type(current) is not TreePathSegment:
            return ()
        if current.children == self.children:
            return (state.advance(state.position + 1),)
        return ()

    def __repr__(self) -> str:
        values = ", ".join(repr(child.value) for child in self.children)
        return f"tree_segment({values})"


@dataclass(frozen=True)
class AnySegment(Expression):
    mode: str = _SAFE

    def __post_init__(self) -> None:
        _require_mode(self.mode)

    def match(self, segments: tuple[Segment, ...], start: int) -> set[int]:
        return super().match(segments, start)

    def match_states(
        self, segments: tuple[Segment, ...], state: _MatchState
    ) -> tuple[_MatchState, ...]:
        if state.position >= len(segments):
            return ()
        if type(segments[state.position]) is not _segment_type(self.mode):
            return ()
        return (state.advance(state.position + 1),)

    def __repr__(self) -> str:
        return "any_segment()" if self.mode == _SAFE else "unsafe_any_segment()"


@dataclass(frozen=True)
class SequenceExpression(Expression):
    parts: tuple[Expression, ...]
    mode: str = _SAFE

    def __post_init__(self) -> None:
        _require_mode(self.mode)
        _require_expression_modes(self.parts, self.mode)
        _require_unique_capture_names(self.parts)

    def match(self, segments: tuple[Segment, ...], start: int) -> set[int]:
        return super().match(segments, start)

    def match_states(
        self, segments: tuple[Segment, ...], state: _MatchState
    ) -> tuple[_MatchState, ...]:
        states = (state,)
        for part in self.parts:
            next_states: list[_MatchState] = []
            for current in states:
                next_states.extend(part.match_states(segments, current))
            states = tuple(next_states)
            if not states:
                break
        return states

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
        _require_unique_capture_names(self.alternatives)

    def match(self, segments: tuple[Segment, ...], start: int) -> set[int]:
        return super().match(segments, start)

    def match_states(
        self, segments: tuple[Segment, ...], state: _MatchState
    ) -> tuple[_MatchState, ...]:
        states: list[_MatchState] = []
        for alternative in self.alternatives:
            states.extend(alternative.match_states(segments, state))
        return tuple(states)

    def __or__(self, other: object) -> Expression:
        return Choice(
            (*self.alternatives, _coerce_expression(other, mode=self.mode)),
            mode=self.mode,
        )

    def __repr__(self) -> str:
        return " | ".join(repr(alternative) for alternative in self.alternatives)


@dataclass(frozen=True)
class Subtree(Expression):
    exclusions: tuple[Expression, ...] = ()
    mode: str = _SAFE

    def __post_init__(self) -> None:
        _require_mode(self.mode)
        _require_expression_modes(self.exclusions, self.mode)
        if _capture_names(self.exclusions):
            raise TypeError("subtree exclusions cannot capture")

    def match(self, segments: tuple[Segment, ...], start: int) -> set[int]:
        return super().match(segments, start)

    def match_states(
        self, segments: tuple[Segment, ...], state: _MatchState
    ) -> tuple[_MatchState, ...]:
        states = [state]
        for end in range(state.position + 1, len(segments) + 1):
            if type(segments[end - 1]) is not _segment_type(self.mode):
                break
            consumed = segments[state.position:end]
            if not self._is_excluded(consumed):
                states.append(state.advance(end))
        return tuple(states)

    def __sub__(self, other: object) -> "Subtree":
        return Subtree(
            (*self.exclusions, _coerce_expression(other, mode=self.mode)),
            mode=self.mode,
        )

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


@dataclass(frozen=True)
class CaptureSubtree(Expression):
    name: str
    encode: str = "path_segment"
    mode: str = _SAFE

    def __post_init__(self) -> None:
        _require_mode(self.mode)
        if self.mode != _SAFE:
            raise ValueError("capture_subtree only supports safe PathSegment paths")
        if not self.name:
            raise ValueError("capture name must not be empty")
        if self.encode != "path_segment":
            raise ValueError('capture encode must be "path_segment"')

    def match(self, segments: tuple[Segment, ...], start: int) -> set[int]:
        return super().match(segments, start)

    def match_states(
        self, segments: tuple[Segment, ...], state: _MatchState
    ) -> tuple[_MatchState, ...]:
        states: list[_MatchState] = []
        for end in range(state.position + 1, len(segments) + 1):
            if type(segments[end - 1]) is not PathSegment:
                break
            captured = segments[state.position:end]
            states.append(
                state.add_capture(
                    self.name,
                    Capture(captured, encode=self.encode),
                    end,
                )
            )
        return tuple(states)

    def __repr__(self) -> str:
        return f"capture_subtree({self.name!r}, encode={self.encode!r})"


@dataclass(frozen=True)
class CaptureTreeSegment(Expression):
    name: str
    encode: str = "path_segment"
    mode: str = _SAFE

    def __post_init__(self) -> None:
        _require_mode(self.mode)
        if self.mode != _SAFE:
            raise ValueError("capture_tree_segment only supports safe paths")
        if not self.name:
            raise ValueError("capture name must not be empty")
        if self.encode != "path_segment":
            raise ValueError('capture encode must be "path_segment"')

    def match(self, segments: tuple[Segment, ...], start: int) -> set[int]:
        return super().match(segments, start)

    def match_states(
        self, segments: tuple[Segment, ...], state: _MatchState
    ) -> tuple[_MatchState, ...]:
        if state.position >= len(segments):
            return ()
        current = segments[state.position]
        if type(current) is not TreePathSegment:
            return ()
        return (
            state.add_capture(
                self.name,
                Capture(current.children, encode=self.encode),
                state.position + 1,
            ),
        )

    def __repr__(self) -> str:
        return f"capture_tree_segment({self.name!r}, encode={self.encode!r})"


def segment(*values: object) -> Expression:
    return _segment(values, mode=_SAFE)


def tree_segment(*values: object) -> Expression:
    return TreeLiteral(_tree_segment_children(values))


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


def capture_subtree(name: str, *, encode: str = "path_segment") -> CaptureSubtree:
    return CaptureSubtree(name, encode=encode)


def capture_tree_segment(name: str, *, encode: str = "path_segment") -> CaptureTreeSegment:
    return CaptureTreeSegment(name, encode=encode)


def tree(*parts: object) -> Expression:
    return _tree(parts, mode=_SAFE)


def unsafe_tree(*parts: object) -> Expression:
    return _tree(parts, mode=_UNSAFE)


def tree_expression(segments: object) -> Expression:
    return tree(
        *(_expression_for_segment(segment_) for segment_ in _coerce_path(segments, mode=_SAFE))
    )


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

    return match(expression, path).matched


def match(expression: object, path: object) -> MatchResult:
    """Return match status and captures for a whole parsed path."""

    if isinstance(path, Expression) and not isinstance(expression, Expression):
        expression, path = path, expression

    if isinstance(expression, Expression):
        path_expression = expression
    else:
        path_expression = _coerce_expression(expression, mode=_SAFE)
    path_segments = _coerce_path(path, mode=path_expression.mode)
    states = path_expression.match_states(path_segments, _MatchState(0))
    for state in states:
        if state.position == len(path_segments):
            return MatchResult(True, state.capture_map())
    return MatchResult(False, {})


def parse_path(
    path: object, *, percent_decoding: str = "none"
) -> tuple[PathSegment | TreePathSegment, ...]:
    if not isinstance(path, str):
        return _coerce_path(path, mode=_SAFE)
    return tuple(
        _parse_safe_raw_segment(part, percent_decoding=percent_decoding)
        for part in path.split("/")
        if part
    )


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


def normalize(path: object) -> tuple[PathSegment | TreePathSegment, ...]:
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

    return tuple(_normalize_segment(part) for part in normalized)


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
        TreePathSegment((PathSegment("private"), PathSegment("passwords.txt"))),
    )
    assert parse_path("files/private%252Fpasswords.txt", percent_decoding="all") == (
        PathSegment("files"),
        TreePathSegment((PathSegment("private"), PathSegment("passwords.txt"))),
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
    assert_false(
        match_path(expr, parse_path("files/private%2Fpasswords.txt", percent_decoding="all"))
    )

    expr = tree(segment("files"), tree_segment("private", "passwords.txt"))
    assert_true(
        match_path(expr, parse_path("files/private%2Fpasswords.txt", percent_decoding="all"))
    )

    # GitLab-style project IDs are captured as one decoded tree segment, then
    # serialized back into one URL path segment for backend use.
    expr = tree(
        segment("api"),
        segment("v4"),
        segment("projects"),
        capture_tree_segment("project_id"),
    )
    result = match(
        expr,
        parse_path("/api/v4/projects/mygroup%2Fmyproject", percent_decoding="all"),
    )
    assert_true(result.matched)
    assert result.captures["project_id"].segments == (
        PathSegment("mygroup"),
        PathSegment("myproject"),
    )
    assert result.captures["project_id"].value == "mygroup/myproject"
    assert result.captures["project_id"].encoded == "mygroup%2Fmyproject"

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
    literals = tuple(
        Literal(_coerce_literal_value(value, mode=mode), mode=mode) for value in values
    )
    if len(literals) == 1:
        return literals[0]
    return SequenceExpression(literals, mode=mode)


def _tree(parts: Iterable[object], *, mode: str) -> Expression:
    return SequenceExpression(
        tuple(_coerce_expression(part, mode=mode) for part in parts),
        mode=mode,
    )


def _tree_segment_children(values: tuple[object, ...]) -> tuple[PathSegment, ...]:
    if not values:
        raise ValueError("tree_segment() needs at least one value")
    if len(values) == 1 and type(values[0]) is TreePathSegment:
        return values[0].children
    children: list[PathSegment] = []
    for value in values:
        if isinstance(value, UnsafePathSegment):
            raise TypeError("tree_segment children must be safe PathSegment values")
        if isinstance(value, TreePathSegment):
            raise TypeError("nested TreePathSegment values are not supported")
        children.append(value if type(value) is PathSegment else PathSegment(str(value)))
    return tuple(children)


def _parse_safe_raw_segment(
    raw_segment: str, *, percent_decoding: str
) -> PathSegment | TreePathSegment:
    decoded = _decode_path(raw_segment, percent_decoding=percent_decoding, strict=True)
    if "/" not in decoded:
        return PathSegment(decoded)
    return TreePathSegment(tuple(PathSegment(part) for part in decoded.split("/")))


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


def _capture_names(expressions: Iterable[Expression]) -> tuple[str, ...]:
    names: list[str] = []
    for expression in expressions:
        if isinstance(expression, (CaptureSubtree, CaptureTreeSegment)):
            names.append(expression.name)
        elif isinstance(expression, SequenceExpression):
            names.extend(_capture_names(expression.parts))
        elif isinstance(expression, Choice):
            names.extend(_capture_names(expression.alternatives))
        elif isinstance(expression, Subtree):
            names.extend(_capture_names(expression.exclusions))
    return tuple(names)


def _require_unique_capture_names(expressions: Iterable[Expression]) -> None:
    names = _capture_names(expressions)
    if len(set(names)) != len(names):
        raise ValueError("duplicate capture name")


def _matches_prefix(expression: Expression, segments: tuple[Segment, ...]) -> bool:
    return any(end > 0 for end in expression.match(segments, 0))


def _coerce_expression(value: object, *, mode: str) -> Expression:
    _require_mode(mode)
    if isinstance(value, Expression):
        if value.mode != mode:
            raise TypeError("cannot mix safe and unsafe path expressions")
        return value
    if isinstance(value, TreePathSegment):
        if mode != _SAFE:
            raise TypeError("unsafe expressions require UnsafePathSegment literals")
        return tree_segment(value)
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
    if mode == _SAFE and type(path) is TreePathSegment:
        return (path,)
    if isinstance(path, Iterable):
        segments = tuple(path)
        if mode == _SAFE and all(
            type(segment_) in {PathSegment, TreePathSegment} for segment_ in segments
        ):
            return segments
        if all(type(segment_) is segment_type for segment_ in segments):
            return segments
        name = segment_type.__name__
        raise TypeError(f"{mode} expressions require {name} paths")
    raise TypeError(f"cannot turn {path!r} into path segments")


def _coerce_any_path(path: object) -> tuple[Segment, ...]:
    if isinstance(path, str):
        return unsafe_parse_path(path)
    if type(path) in {PathSegment, TreePathSegment, UnsafePathSegment}:
        return (path,)
    if isinstance(path, Iterable):
        segments = tuple(path)
        if all(
            type(segment_) in {PathSegment, TreePathSegment, UnsafePathSegment}
            for segment_ in segments
        ):
            return segments
    raise TypeError("path must contain PathSegment or UnsafePathSegment values")


def _expression_for_segment(segment_: Segment) -> Expression:
    if type(segment_) is PathSegment:
        return segment(segment_)
    if type(segment_) is TreePathSegment:
        return tree_segment(segment_)
    if type(segment_) is UnsafePathSegment:
        return unsafe_segment(segment_)
    raise TypeError(f"unknown path segment {segment_!r}")


def _normalize_segment(segment_: Segment) -> PathSegment | TreePathSegment:
    if type(segment_) is PathSegment:
        return segment_
    if type(segment_) is TreePathSegment:
        return segment_
    return PathSegment(segment_.value)


def _coerce_literal_value(value: object, *, mode: str) -> str:
    if isinstance(value, TreePathSegment):
        raise TypeError("tree path literals require tree_segment()")
    if mode == _SAFE and isinstance(value, UnsafePathSegment):
        raise TypeError("safe expressions require PathSegment literals")
    if mode == _UNSAFE and isinstance(value, PathSegment):
        raise TypeError("unsafe expressions require UnsafePathSegment literals")
    return _segment_value(value)


def _segment_value(value: object) -> str:
    if isinstance(value, (PathSegment, TreePathSegment, UnsafePathSegment)):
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
        and "/" not in value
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
    "Capture",
    "CaptureSubtree",
    "CaptureTreeSegment",
    "Choice",
    "Expression",
    "Literal",
    "MAX_PERCENT_DECODE_PASSES",
    "MatchResult",
    "PathPolicyError",
    "PathSegment",
    "SequenceExpression",
    "Subtree",
    "TreeLiteral",
    "TreePathSegment",
    "UnsafePathSegment",
    "any_segment",
    "assert_false",
    "assert_true",
    "capture_tree_segment",
    "capture_subtree",
    "explore",
    "match",
    "match_path",
    "normalize",
    "parse_path",
    "segment",
    "subtree",
    "tree",
    "tree_expression",
    "tree_segment",
    "unsafe_any_segment",
    "unsafe_parse_path",
    "unsafe_segment",
    "unsafe_subtree",
    "unsafe_tree",
    "unsafe_tree_expression",
    "unsafe_urldecode",
]
