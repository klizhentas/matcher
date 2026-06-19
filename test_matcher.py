import unittest

from matcher import (
    PathPolicyError,
    PathSegment,
    UnsafePathSegment,
    any_segment,
    explore,
    match_path,
    normalize,
    parse_path,
    segment,
    subtree,
    tree,
    tree_expression,
    unsafe_any_segment,
    unsafe_parse_path,
    unsafe_segment,
    unsafe_subtree,
    unsafe_tree,
    unsafe_tree_expression,
)


class MatcherTests(unittest.TestCase):
    def test_explore_spec_runs(self):
        explore()

    def test_path_segment_is_always_safe(self):
        self.assertEqual(PathSegment("files").value, "files")

        for value in ("private%2Fpasswords.txt", ".", "..", "bad\x00name", ""):
            with self.subTest(value=value):
                with self.assertRaises(PathPolicyError):
                    PathSegment(value)

    def test_unsafe_path_segment_accepts_unsafe_values(self):
        for value in ("private%2Fpasswords.txt", ".", "..", "bad\x00name", ""):
            with self.subTest(value=value):
                self.assertEqual(UnsafePathSegment(value).value, value)

    def test_parse_path_rejects_unsafe_segments_by_default(self):
        with self.assertRaises(PathPolicyError):
            parse_path("files/private%2Fpasswords.txt")

        with self.assertRaises(PathPolicyError):
            parse_path("files/../passwords.txt")

    def test_unsafe_parse_path_preserves_unsafe_segments(self):
        self.assertEqual(
            unsafe_parse_path("files/private%2Fpasswords.txt"),
            (UnsafePathSegment("files"), UnsafePathSegment("private%2Fpasswords.txt")),
        )

    def test_parse_path_can_decode_all_percent_encodings_to_safe_segments(self):
        self.assertEqual(
            parse_path("files/private%252Fpasswords.txt", percent_decoding="all"),
            (PathSegment("files"), PathSegment("private"), PathSegment("passwords.txt")),
        )

    def test_parse_path_decode_all_is_strict(self):
        with self.assertRaises(PathPolicyError):
            parse_path("files/private%2Gpasswords.txt", percent_decoding="all")

        with self.assertRaises(PathPolicyError):
            parse_path("files/private%25passwords.txt", percent_decoding="all")

        with self.assertRaises(PathPolicyError):
            parse_path("files/%FF", percent_decoding="all")

        with self.assertRaises(ValueError):
            parse_path("files/private", percent_decoding="once")

    def test_decode_all_does_not_make_traversal_or_control_characters_safe(self):
        with self.assertRaises(PathPolicyError):
            parse_path("/files/private%2F..%2Fpasswords.txt", percent_decoding="all")

        with self.assertRaises(PathPolicyError):
            parse_path("files/private%00passwords.txt", percent_decoding="all")

    def test_normalize_resolves_dot_dot_and_returns_safe_segments(self):
        self.assertEqual(
            normalize(unsafe_parse_path("/files/private/../passwords.txt")),
            (PathSegment("files"), PathSegment("passwords.txt")),
        )

        with self.assertRaises(PathPolicyError):
            normalize(unsafe_parse_path("/../passwords.txt"))

        with self.assertRaises(PathPolicyError):
            normalize(unsafe_parse_path("/files/private%2Fpasswords.txt"))

    def test_literal_match_uses_selected_decode_policy(self):
        expr = tree(segment("files"), segment("private"), segment("passwords.txt"))

        self.assertTrue(match_path(expr, parse_path("files/private/passwords.txt")))
        self.assertTrue(
            match_path(expr, parse_path("files/private%2Fpasswords.txt", percent_decoding="all"))
        )

        with self.assertRaises(PathPolicyError):
            parse_path("files/private%2Fpasswords.txt")

    def test_safe_literals_cannot_name_unsafe_segments(self):
        for value in ("private%2Fpasswords.txt", ".", "..", "bad\x00name", ""):
            with self.subTest(value=value):
                with self.assertRaises(PathPolicyError):
                    segment(value)

    def test_safe_matchers_require_path_segments(self):
        expr = tree(segment("files"), subtree())

        self.assertTrue(match_path(expr, parse_path("files/private/passwords.txt")))

        with self.assertRaises(TypeError):
            match_path(expr, unsafe_parse_path("files/private/passwords.txt"))

    def test_unsafe_matchers_require_unsafe_path_segments(self):
        expr = unsafe_tree(unsafe_segment("files"), unsafe_subtree())

        self.assertTrue(match_path(expr, unsafe_parse_path("files/../passwords.txt")))

        with self.assertRaises(TypeError):
            match_path(expr, parse_path("files/private/passwords.txt"))

        with self.assertRaises(TypeError):
            match_path(expr, "files/private/passwords.txt")

    def test_mixed_safe_and_unsafe_expressions_are_rejected(self):
        with self.assertRaises(TypeError):
            tree(segment("files"), unsafe_subtree())

        with self.assertRaises(TypeError):
            unsafe_tree(unsafe_segment("files"), subtree())

        with self.assertRaises(TypeError):
            segment("files") | unsafe_segment("folders")

    def test_unsafe_matchers_make_exceptions_explicit(self):
        encoded_path = unsafe_parse_path("files/private%2Fpasswords.txt")
        traversal_path = unsafe_parse_path("files/../passwords.txt")

        expr = unsafe_tree(unsafe_segment("files"), unsafe_segment("private%2Fpasswords.txt"))
        self.assertTrue(match_path(expr, encoded_path))

        expr = unsafe_tree(unsafe_segment("files"), unsafe_subtree())
        self.assertTrue(match_path(expr, traversal_path))

        expr = unsafe_tree(unsafe_any_segment(), unsafe_subtree() - unsafe_segment("private"))
        self.assertFalse(match_path(expr, unsafe_parse_path("files/private")))
        self.assertTrue(match_path(expr, unsafe_parse_path("files/public")))

        self.assertTrue(match_path(unsafe_tree_expression(encoded_path), encoded_path))

    def test_unsafe_parse_path_allows_literal_percent_after_decoding(self):
        self.assertEqual(
            unsafe_parse_path("files/private%25passwords.txt", percent_decoding="all"),
            (UnsafePathSegment("files"), UnsafePathSegment("private%passwords.txt")),
        )

    def test_subtree_exclusions_apply_to_consumed_suffix_prefixes(self):
        expr = tree(segment("files"), subtree() - segment("private"))

        self.assertFalse(match_path(expr, parse_path("files/private")))
        self.assertFalse(match_path(expr, parse_path("files/private/passwords.txt")))
        self.assertTrue(match_path(expr, parse_path("files/public/passwords.txt")))
        self.assertTrue(match_path(expr, parse_path("files/public/private")))

    def test_specific_exclusion_allows_sibling_paths(self):
        expr = tree(segment("files"), subtree() - segment("private", "specific.txt"))

        self.assertFalse(match_path(expr, parse_path("files/private/specific.txt")))
        self.assertFalse(match_path(expr, parse_path("files/private/specific.txt/more")))
        self.assertTrue(match_path(expr, parse_path("files/private/other.txt")))

    def test_alternatives_and_any_segment(self):
        expr = tree(segment("files") | segment("folders"), subtree() - segment("private"))
        self.assertTrue(match_path(expr, parse_path("folders/public")))
        self.assertFalse(match_path(expr, parse_path("folders/private")))

        expr = tree(any_segment(), subtree() - segment("private"))
        self.assertTrue(match_path(expr, parse_path("files/public")))
        self.assertFalse(match_path(expr, parse_path("files/private")))

    def test_tree_expression_from_parsed_path(self):
        path = parse_path("files/private/passwords.txt")
        self.assertTrue(match_path(tree_expression(path), path))

        with self.assertRaises(TypeError):
            tree_expression(unsafe_parse_path("files/private%2Fpasswords.txt"))

    def test_unsafe_tree_expression_from_unsafe_path(self):
        path = unsafe_parse_path("files/private%2Fpasswords.txt")
        self.assertTrue(match_path(unsafe_tree_expression(path), path))

        with self.assertRaises(TypeError):
            unsafe_tree_expression(parse_path("files/private/passwords.txt"))

    def test_original_match_path_argument_order_still_works(self):
        path = parse_path("files/private/passwords.txt")
        expr = tree(segment("files"), segment("private"), segment("passwords.txt"))

        self.assertTrue(match_path(path, expr))


if __name__ == "__main__":
    unittest.main()
