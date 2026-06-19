import unittest

from matcher import (
    PathPolicyError,
    PathSegment,
    any_segment,
    explore,
    match_path,
    normalize,
    parse_path,
    segment,
    subtree,
    tree,
    tree_expression,
    unsafe_parse_path,
    unsafe_segment,
    unsafe_subtree,
    unsafe_tree_expression,
)


class MatcherTests(unittest.TestCase):
    def test_explore_spec_runs(self):
        explore()

    def test_parse_path_does_not_decode_by_default(self):
        self.assertEqual(
            parse_path("files/private%2Fpasswords.txt"),
            (PathSegment("files"), PathSegment("private%2Fpasswords.txt")),
        )

    def test_parse_path_can_decode_all_percent_encodings(self):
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

    def test_normalize_resolves_dot_dot_when_caller_requests_it(self):
        self.assertEqual(
            normalize(unsafe_parse_path("/files/private/../passwords.txt")),
            (PathSegment("files"), PathSegment("passwords.txt")),
        )

    def test_literal_match_uses_selected_decode_policy(self):
        expr = tree(segment("files"), segment("private"), segment("passwords.txt"))

        self.assertTrue(match_path(expr, parse_path("files/private/passwords.txt")))
        self.assertFalse(match_path(expr, parse_path("files/private%2Fpasswords.txt")))
        self.assertTrue(
            match_path(expr, parse_path("files/private%2Fpasswords.txt", percent_decoding="all"))
        )

    def test_safe_literals_cannot_name_unsafe_segments(self):
        for value in ("private%2Fpasswords.txt", ".", "..", "bad\x00name", ""):
            with self.subTest(value=value):
                with self.assertRaises(PathPolicyError):
                    segment(value)

    def test_safe_matchers_reject_encoded_segments(self):
        encoded_path = parse_path("files/private%2Fpasswords.txt")

        self.assertFalse(match_path(tree(segment("files"), subtree()), encoded_path))
        self.assertFalse(match_path(tree(segment("files"), any_segment()), encoded_path))

    def test_safe_matchers_reject_unnormalized_traversal(self):
        traversal_path = parse_path("files/../passwords.txt")

        self.assertFalse(match_path(tree(segment("files"), subtree()), traversal_path))
        self.assertFalse(match_path(tree(segment("files"), any_segment(), segment("passwords.txt")), traversal_path))

    def test_decode_all_does_not_make_traversal_safe(self):
        path = parse_path("/files/private%2F..%2Fpasswords.txt", percent_decoding="all")

        self.assertEqual(
            path,
            (
                PathSegment("files"),
                PathSegment("private"),
                PathSegment(".."),
                PathSegment("passwords.txt"),
            ),
        )
        self.assertFalse(match_path(tree(segment("files"), subtree()), path))

    def test_decode_all_does_not_make_control_characters_safe(self):
        path = parse_path("files/private%00passwords.txt", percent_decoding="all")

        self.assertFalse(match_path(tree(segment("files"), any_segment()), path))
        self.assertTrue(match_path(tree(segment("files"), unsafe_segment("private\x00passwords.txt")), path))

    def test_explicit_normalization_can_make_path_safe(self):
        expr = tree(segment("files"), subtree())
        path = normalize(unsafe_parse_path("/files/private/../passwords.txt"))

        self.assertTrue(match_path(expr, path))

    def test_unsafe_matchers_make_exceptions_explicit(self):
        encoded_path = parse_path("files/private%2Fpasswords.txt")
        traversal_path = parse_path("files/../passwords.txt")

        self.assertTrue(match_path(tree(segment("files"), unsafe_segment("private%2Fpasswords.txt")), encoded_path))
        self.assertTrue(match_path(tree(segment("files"), unsafe_subtree()), traversal_path))
        self.assertTrue(match_path(unsafe_tree_expression(encoded_path), encoded_path))

    def test_unsafe_parse_path_allows_literal_percent_after_decoding(self):
        self.assertEqual(
            unsafe_parse_path("files/private%25passwords.txt", percent_decoding="all"),
            (PathSegment("files"), PathSegment("private%passwords.txt")),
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
        self.assertFalse(match_path(tree(any_segment()), parse_path("private%2Fpasswords.txt")))

    def test_tree_expression_from_parsed_path(self):
        path = parse_path("files/private/passwords.txt")
        self.assertTrue(match_path(tree_expression(path), path))

        with self.assertRaises(PathPolicyError):
            tree_expression(parse_path("files/private%2Fpasswords.txt"))

    def test_original_match_path_argument_order_still_works(self):
        path = parse_path("files/private/passwords.txt")
        expr = tree(segment("files"), segment("private"), segment("passwords.txt"))

        self.assertTrue(match_path(path, expr))


if __name__ == "__main__":
    unittest.main()
