import unittest

from matcher import (
    Capture,
    MatchResult,
    PathPolicyError,
    PathSegment,
    TreePathSegment,
    UnsafePathSegment,
    any_segment,
    capture_tree_segment,
    capture_subtree,
    explore,
    match,
    match_path,
    normalize,
    parse_path,
    segment,
    subtree,
    tree,
    tree_expression,
    tree_segment,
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

        for value in (
            "private%2Fpasswords.txt",
            "private/passwords.txt",
            ".",
            "..",
            "bad\x00name",
            "",
        ):
            with self.subTest(value=value):
                with self.assertRaises(PathPolicyError):
                    PathSegment(value)

    def test_tree_path_segment_contains_safe_children(self):
        segment_ = TreePathSegment((PathSegment("mygroup"), PathSegment("myproject")))

        self.assertEqual(segment_.value, "mygroup/myproject")
        self.assertEqual(segment_.encoded, "mygroup%2Fmyproject")

        with self.assertRaises(PathPolicyError):
            TreePathSegment(())

        with self.assertRaises(TypeError):
            TreePathSegment((UnsafePathSegment(".."),))

    def test_unsafe_path_segment_accepts_unsafe_values(self):
        for value in (
            "private%2Fpasswords.txt",
            "private/passwords.txt",
            ".",
            "..",
            "bad\x00name",
            "",
        ):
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

    def test_parse_path_decodes_one_pass_percent_encodings_to_tree_segments(self):
        self.assertEqual(
            parse_path("files/private%2Fpasswords.txt", percent_decoding="all"),
            (
                PathSegment("files"),
                TreePathSegment((PathSegment("private"), PathSegment("passwords.txt"))),
            ),
        )

    def test_parse_path_decode_all_is_strict(self):
        with self.assertRaises(PathPolicyError):
            parse_path("files/private%2Gpasswords.txt", percent_decoding="all")

        with self.assertRaises(PathPolicyError):
            parse_path("files/private%25passwords.txt", percent_decoding="all")

        with self.assertRaises(PathPolicyError):
            parse_path("files/%FF", percent_decoding="all")

        for path in (
            "files/private%252Fpasswords.txt",
            "files/%252E%252E",
            "files/mygroup%252F..",
        ):
            with self.subTest(path=path):
                with self.assertRaises(PathPolicyError):
                    parse_path(path, percent_decoding="all")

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
        self.assertFalse(
            match_path(expr, parse_path("files/private%2Fpasswords.txt", percent_decoding="all"))
        )
        self.assertTrue(
            match_path(
                tree(segment("files"), tree_segment("private", "passwords.txt")),
                parse_path("files/private%2Fpasswords.txt", percent_decoding="all"),
            )
        )

        with self.assertRaises(PathPolicyError):
            parse_path("files/private%2Fpasswords.txt")

    def test_match_returns_result_without_captures_for_plain_expression(self):
        expr = tree(segment("files"), segment("private"), segment("passwords.txt"))
        result = match(expr, parse_path("files/private/passwords.txt"))

        self.assertEqual(result, MatchResult(True, {}))

        result = match(expr, parse_path("files/private/other.txt"))
        self.assertEqual(result, MatchResult(False, {}))

    def test_capture_tree_segment_reencodes_gitlab_project_id(self):
        expr = tree(
            segment("api"),
            segment("v4"),
            segment("projects"),
            capture_tree_segment("project_id"),
        )
        path = parse_path("/api/v4/projects/mygroup%2Fmyproject", percent_decoding="all")

        result = match(expr, path)

        self.assertTrue(result.matched)
        self.assertEqual(
            path,
            (
                PathSegment("api"),
                PathSegment("v4"),
                PathSegment("projects"),
                TreePathSegment((PathSegment("mygroup"), PathSegment("myproject"))),
            ),
        )
        self.assertEqual(
            result.captures["project_id"],
            Capture((PathSegment("mygroup"), PathSegment("myproject"))),
        )
        self.assertEqual(result.captures["project_id"].value, "mygroup/myproject")
        self.assertEqual(result.captures["project_id"].encoded, "mygroup%2Fmyproject")
        self.assertTrue(match_path(expr, path))
        self.assertFalse(
            match_path(
                tree(
                    segment("api"),
                    segment("v4"),
                    segment("projects"),
                    capture_subtree("project_id"),
                ),
                path,
            )
        )

    def test_capture_tree_segment_uses_safe_parse_rejections(self):
        expr = tree(
            segment("api"),
            segment("v4"),
            segment("projects"),
            capture_tree_segment("project_id"),
        )

        for path in (
            "/api/v4/projects/%2E%2E",
            "/api/v4/projects/mygroup%2F..",
            "/api/v4/projects/mygroup%00myproject",
            "/api/v4/projects/mygroup%25myproject",
        ):
            with self.subTest(path=path):
                with self.assertRaises(PathPolicyError):
                    parse_path(path, percent_decoding="all")

        self.assertFalse(match_path(expr, parse_path("/api/v4/projects")))

    def test_duplicate_capture_names_are_rejected(self):
        with self.assertRaises(ValueError):
            tree(capture_subtree("path"), capture_subtree("path"))

        with self.assertRaises(ValueError):
            capture_subtree("path") | capture_subtree("path")

        with self.assertRaises(ValueError):
            tree(capture_tree_segment("path"), capture_subtree("path"))

        with self.assertRaises(ValueError):
            capture_tree_segment("path") | capture_tree_segment("path")

        with self.assertRaises(TypeError):
            subtree() - capture_subtree("path")

        with self.assertRaises(ValueError):
            capture_subtree("")

        with self.assertRaises(ValueError):
            capture_tree_segment("")

    def test_capture_subtree_rejects_unsafe_paths(self):
        expr = tree(segment("files"), capture_subtree("rest"))

        with self.assertRaises(TypeError):
            match(expr, unsafe_parse_path("files/private"))

    def test_capture_tree_segment_rejects_plain_and_unsafe_segments(self):
        expr = tree(segment("files"), capture_tree_segment("rest"))

        self.assertFalse(match_path(expr, parse_path("files/private")))
        with self.assertRaises(TypeError):
            match(expr, unsafe_parse_path("files/private%2Fproject"))

    def test_tree_segment_preserves_encoded_slash_boundary(self):
        path = parse_path("/a/b/c%2Fd/e", percent_decoding="all")

        self.assertEqual(
            path,
            (
                PathSegment("a"),
                PathSegment("b"),
                TreePathSegment((PathSegment("c"), PathSegment("d"))),
                PathSegment("e"),
            ),
        )
        self.assertTrue(
            match_path(
                tree(segment("a"), segment("b"), tree_segment("c", "d"), segment("e")),
                path,
            )
        )
        self.assertFalse(
            match_path(
                tree(segment("a"), segment("b"), segment("c"), segment("d"), segment("e")),
                path,
            )
        )

    def test_tree_segment_avoids_plain_path_ambiguity(self):
        tree_expr = tree(segment("a"), segment("b"), capture_tree_segment("name"), segment("e"))

        tree_path = parse_path("/a/b/c%2Fd/e", percent_decoding="all")
        plain_path = parse_path("/a/b/c/d/e", percent_decoding="all")
        joined_path = parse_path("/a/b/cd/e", percent_decoding="all")

        self.assertTrue(match_path(tree_expr, tree_path))
        self.assertFalse(match_path(tree_expr, plain_path))
        self.assertFalse(match_path(tree_expr, joined_path))
        self.assertEqual(match(tree_expr, tree_path).captures["name"].value, "c/d")

    def test_subtree_does_not_flatten_tree_segments(self):
        expr = tree(segment("a"), subtree(), segment("e"))
        path = parse_path("/a/b/c%2Fd/e", percent_decoding="all")

        self.assertFalse(match_path(expr, path))

    def test_capture_encoding_escapes_path_segment_reserved_chars(self):
        capture = Capture((PathSegment("my group"), PathSegment("project+one")))

        self.assertEqual(capture.value, "my group/project+one")
        self.assertEqual(capture.encoded, "my%20group%2Fproject%2Bone")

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

        path = parse_path("files/private%2Fpasswords.txt", percent_decoding="all")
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
