import unittest

from matcher import (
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
    urldecode,
)


class MatcherTests(unittest.TestCase):
    def test_explore_spec_runs(self):
        explore()

    def test_parse_path_does_not_decode(self):
        self.assertEqual(
            parse_path("files/private%2Fpasswords.txt"),
            (PathSegment("files"), PathSegment("private%2Fpasswords.txt")),
        )

    def test_decode_then_parse_splits_decoded_slashes(self):
        self.assertEqual(
            parse_path(urldecode("files/private%252Fpasswords.txt", 2)),
            (PathSegment("files"), PathSegment("private"), PathSegment("passwords.txt")),
        )

    def test_normalize_resolves_dot_dot_after_decode(self):
        self.assertEqual(
            parse_path(normalize(urldecode("/files/private%2F..%2Fpasswords.txt"))),
            (PathSegment("files"), PathSegment("passwords.txt")),
        )

    def test_literal_match(self):
        expr = tree(segment("files"), segment("private"), segment("passwords.txt"))

        self.assertTrue(match_path(expr, parse_path("files/private/passwords.txt")))
        self.assertFalse(match_path(expr, parse_path("files/private%2Fpasswords.txt")))
        self.assertTrue(match_path(expr, parse_path(urldecode("files/private%2Fpasswords.txt"))))

    def test_subtree_rejects_percent_encoded_segments(self):
        expr = tree(segment("files"), subtree())

        self.assertFalse(match_path(expr, parse_path("files/private%2Fpasswords.txt")))
        self.assertTrue(match_path(expr, parse_path("files/private/passwords.txt")))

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

    def test_original_match_path_argument_order_still_works(self):
        path = parse_path("files/private/passwords.txt")
        expr = tree(segment("files"), segment("private"), segment("passwords.txt"))

        self.assertTrue(match_path(path, expr))


if __name__ == "__main__":
    unittest.main()
