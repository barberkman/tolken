"""Tests for tolken.py. Run: python -m unittest test_tolken

No llama-server is needed; the server functions run against a fake one.
"""
import contextlib
import http.server
import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import unittest
from unittest import mock

import bench
import tolken

tolken.apply_settings(bench.SETTINGS)  # the tests do not depend on the defaults tolken comes with
tolken.SESSIONS = None  # the tests' sessions are not kept


def write(path, text):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def read_bytes(path):
    with open(path, "rb") as f:
        return f.read()


class Out(io.StringIO):
    """Stands in for sys.stdout, which main() reconfigures."""

    def reconfigure(self, **_):
        pass


class InTempDir(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(tmp.name)
        out = contextlib.redirect_stdout(io.StringIO())
        self.printed = out.__enter__()
        self.addCleanup(out.__exit__, None, None, None)


class Pins(InTempDir):
    def test_whole_file_and_range(self):
        write("src/a.py", "x\n")
        self.assertEqual(tolken.parse_pins("see @src/a.py and @src/a.py:2-5."),
                         [["src/a.py", 1, None], ["src/a.py", 2, 5]])

    def test_absolute_path_with_range(self):
        write("a.py", "x\n")
        [(path, start, end)] = tolken.parse_pins("@" + os.path.abspath("a.py") + ":10-20")
        self.assertTrue(os.path.samefile(path, "a.py"))
        self.assertEqual((start, end), (10, 20))

    def test_mention_that_is_not_a_file_is_ignored(self):
        self.assertEqual(tolken.parse_pins("use @property or mail me@example.com"), [])

    def test_snippet_clamps_range(self):
        write("a.py", "one\ntwo\nthree\n")
        self.assertEqual(tolken.snippet(["a.py", 2, 99]), "--- a.py (lines 2-3 of 3) ---\ntwo\nthree")
        self.assertEqual(tolken.label(["a.py", 1, None]), "a.py")
        self.assertEqual(tolken.label(["a.py", 2, 9]), "a.py:2-9")


class Search(InTempDir):
    def test_identifier_file_ranks_best_and_skipped_dirs_are_not_read(self):
        write("src/auth.py", "import os\n\ndef check_token(token):\n    return token\n")
        write("src/other.py", "# token handling notes\n")
        write("node_modules/x.js", "function check_token() {}\n")
        write(".git/y", "check_token\n")
        found = tolken.search("what does check_token do with the token?", 10_000)
        self.assertEqual(found[-1], ["src/auth.py", 1, 4])
        self.assertEqual({entry[0] for entry in found}, {"src/auth.py", "src/other.py"})

    def test_too_common_word_is_dropped(self):
        write("big.py", "widget = 1\n" * (tolken.COMMON + 1))
        write("tree.py", "def render_widget_tree():\n    pass\n")
        self.assertEqual(tolken.search("widget", 10_000), [])
        self.assertEqual(tolken.search("widget render_widget_tree", 10_000), [["tree.py", 1, 2]])

    def test_the_search_ends_once_every_word_is_known_to_be_too_common(self):
        paths = [f"f{number:03}.py" for number in range(300)]
        for path in paths:
            write(path, "widget = 1\n")
        read, real = [], tolken.read_text

        def reading(path, errors="strict"):
            read.append(path)
            time.sleep(0.001)  # so that the files are not all read before the first of them are looked at
            return real(path, errors)

        with mock.patch.object(tolken, "THREADS", 1), mock.patch.object(tolken, "read_text", reading):
            self.assertEqual(tolken.search("widget", 10_000, paths), [])
        self.assertLess(len(read), 250)  # widget was on over COMMON lines after 201 files

    def test_nearby_hits_merge_and_budget_limits(self):
        write("a.py", "\n".join(f"line{i}" for i in range(1, 201)) + "\n")
        self.assertEqual(tolken.search("line50 line60 line150", 100_000),
                         [["a.py", 140, 170], ["a.py", 40, 80]])
        self.assertEqual(tolken.search("line50 line60 line150", 50), [["a.py", 40, 80]])

    def test_no_usable_words(self):
        self.assertEqual(tolken.search("why does it not work?", 10_000), [])


class Project(InTempDir):
    def test_map_lists_text_files(self):
        write("README.md", "# Demo\n")
        write("src/a.py", "a\n")
        write("node_modules/x.js", "x\n")
        write("logo.bin", "a\0b")
        name = os.path.basename(os.getcwd())
        self.assertEqual(tolken.project_map(1000), f"Project folder: {name}\nFiles:\nREADME.md\nsrc/a.py")

    def test_map_collapses_deep_directories_to_fit(self):
        for i in range(30):
            write(f"src/ui/widget_{i:02}.cpp", "x\n")
        write("src/main.cpp", "x\n")
        write("top.txt", "x\n")
        self.assertTrue(tolken.project_map(60).endswith("Files:\ntop.txt\nsrc/main.cpp\nsrc/ui/ (30 files)"))
        self.assertTrue(tolken.project_map(30).endswith("Files:\ntop.txt\nsrc/ (31 files)"))

    def test_map_collapses_one_folder_at_a_time_largest_first(self):
        for i in range(30):
            write(f"app/big/file_{i:02}.py", "x\n")
        write("app/small/one.py", "x\n")
        write("app/small/two.py", "x\n")
        # The large folder is collapsed; the small one beside it, at the same depth, still fits whole.
        self.assertTrue(tolken.project_map(80).endswith(
            "Files:\napp/big/ (30 files)\napp/small/one.py\napp/small/two.py"))

    def test_search_and_requests_use_the_file_list_they_are_given(self):
        write("a.py", "zzz_marker = 1\n")
        self.assertEqual(tolken.search("where is zzz_marker", 10_000, []), [])
        self.assertEqual(tolken.search("where is zzz_marker", 10_000, ["a.py"]), [["a.py", 1, 1]])
        self.assertEqual(tolken.requested("NEED: a.py", []), [])
        self.assertEqual(tolken.requested("NEED: a.py", ["a.py"]), [["a.py", 1, None]])

    def test_whether_a_file_is_text_is_remembered_until_it_changes(self):
        write("a.dat", "text\n")
        self.assertTrue(tolken.is_text("a.dat"))
        with mock.patch("builtins.open", side_effect=AssertionError("opened again")):
            self.assertTrue(tolken.is_text("a.dat"))  # unchanged: not opened again
        write("a.dat", "bin\0ary\n")
        self.assertFalse(tolken.is_text("a.dat"))

    @unittest.skipUnless(shutil.which("git"), "git is not installed")
    def test_in_a_git_work_tree_ignored_files_are_left_out(self):
        subprocess.run(["git", "init", "-q"], check=True)
        write(".gitignore", "secret.txt\n")
        for path in ("secret.txt", "kept.txt", "sub/b.py", "sub/a.py", "build/out.txt", ".hidden/x.txt"):
            write(path, "x\n")
        self.assertEqual(list(tolken.project_files()), [".gitignore", "kept.txt", "sub/a.py", "sub/b.py"])
        with mock.patch.object(tolken, "git_files", lambda: None):  # outside git: every file, as before
            self.assertIn("secret.txt", list(tolken.project_files()))

    def test_when_git_takes_too_long_over_untracked_files_only_tracked_ones_are_listed(self):
        ran = []

        def run(command, **options):
            ran.append(command)
            if "--others" in command:
                raise subprocess.TimeoutExpired(command, options["timeout"])
            return subprocess.CompletedProcess(command, 0, b"a.py\0src/b.py\0")

        with mock.patch.object(tolken, "UNTRACKED", True), mock.patch.object(tolken.subprocess, "run", run):
            self.assertEqual(tolken.git_files(), ["a.py", "src/b.py"])  # not every file there is, ignored ones too
            self.assertEqual(tolken.git_files(), ["a.py", "src/b.py"])
        self.assertEqual(["--others" in command for command in ran], [True, False, False])  # not waited for again

    def test_a_large_project_is_listed_showing_how_far_it_is_and_esc_ends_it(self):
        for number in range(40):
            write(f"f{number:02}.py", "x\n")
        write("logo.bin", "a\0b")
        session, real = tolken.Session(mock.Mock()), tolken.is_text

        def slowly(path):
            time.sleep(0.03)
            return real(path)

        with mock.patch.object(tolken, "THREADS", 4), mock.patch.object(tolken, "is_text", slowly):
            self.assertEqual(tolken.readable_files(session), [f"f{number:02}.py" for number in range(40)])
        shown = [call.args[0] for call in session.ui.activity.call_args_list]
        self.assertTrue(shown)
        for text in shown:
            self.assertRegex(text, r"^listing project · \d+ of 41 files$")

        def cancelling(path):
            session.stopped = True
            return True

        with mock.patch.object(tolken, "is_text", cancelling):
            self.assertLess(len(tolken.readable_files(session)), 40)  # cut short

    def test_heads_share_the_budget(self):
        for name in ("a.py", "b.py"):
            write(name, "\n".join(f"line{i}" for i in range(1, 501)) + "\n")
        write("small.py", "s\n")
        write("data.bin", "a\0b")
        self.assertEqual(tolken.heads(["a.py", "b.py"], 3_000), [["a.py", 1, 150], ["b.py", 1, 150]])
        self.assertEqual(tolken.heads(["small.py", "data.bin", "missing.py"], 3_000), [["small.py", 1, None]])

    def test_requested_files(self):
        for path in ("main.py", "src/Cart.cpp", "src/cart.h", "docs/a.md", "docs/b.md"):
            write(path, "x\n")
        self.assertEqual(tolken.requested("NEED: main.py, `cart.cpp` docs/"), [
            ["main.py", 1, None], ["src/Cart.cpp", 1, None], ["docs/a.md", 1, None], ["docs/b.md", 1, None]])
        self.assertEqual(tolken.requested("Let me look.\nNEED: src/cart.h:5-9\nNEED: main.py\n"),
                         [["src/cart.h", 5, 9], ["main.py", 1, None]])
        write("logo.bin", "a\0b")
        self.assertEqual(tolken.requested("NEED: nothing.txt ../outside.txt logo.bin"), [])
        self.assertEqual(tolken.requested("You need to pin a file."), [])
        folder = os.path.basename(os.getcwd())  # a name the prompt shows as "Project folder:"
        self.assertEqual(tolken.requested(f"NEED: {folder}/main.py"), [["main.py", 1, None]])

    def test_requested_files_with_a_star(self):
        for path in ("main.py", "src/cart.cpp", "src/cart.h", "src/[id].h", "docs/a.md"):
            write(path, "x\n")
        self.assertEqual(tolken.requested("NEED: src/c*.h main.py"), [["src/cart.h", 1, None], ["main.py", 1, None]])
        self.assertEqual(tolken.requested("NEED: *.cpp"), [["src/cart.cpp", 1, None]])
        self.assertEqual(tolken.requested("NEED: [id]*"), [["src/[id].h", 1, None]])  # only the * is special
        self.assertEqual(tolken.requested("NEED: *.txt c*.h:2-3"), [["src/cart.h", 2, 3]])

    def test_tool_calls_that_end_an_answer_are_spelled_as_file_requests(self):
        def call(function, **parameters):
            given = "".join(f"<parameter={name}>\n{value}\n</parameter>\n" for name, value in parameters.items())
            return f"<tool_call>\n<function={function}\n{given}</function>\n</tool_call>"

        for made, line in ((call("read>", file="src/a.h"), "NEED: src/a.h"),
                           (call("Read>", file_path="src/a.h"), "NEED: src/a.h"),
                           (call("edit>", file="src/a.h"), "NEED: src/a.h"),
                           (call("ls -la src/ docs/"), "NEED: src/ docs/"),
                           (call("cat src/*.h main.py"), "NEED: src/*.h main.py"),
                           (call("NEED: src/a.h main.py"), "NEED: src/a.h main.py"),
                           (call("write>", file="a.py", content="one\ntwo"), "NEED: a.py"),  # not its lines
                           (call("pwd>"), "")):
            self.assertEqual(tolken.spelled(f"Let me look.\n\n{made}\n"), f"Let me look.\n\n{line}\n", made)
        self.assertEqual(tolken.spelled(call("read>", file="a.py") + "\n" + call("read>", file="b.py")),
                         "NEED: a.py\nNEED: b.py")
        for other in ("It is written so:\n```\n" + call("read>", file="a.py") + "\n```\nDONE",  # shown, not made
                      "NEED: a.py", "<tool_call>\n<function=read>\n<parameter=file>\na.py"):  # the last: cut off
            self.assertEqual(tolken.spelled(other), other)

    def test_within_drops_from_the_front(self):
        write("a.txt", "a" * 100 + "\n")
        write("b.txt", "b\n")
        entries = [["a.txt", 1, None], ["b.txt", 1, None]]
        self.assertEqual(tolken.within(entries, 10_000), entries)
        self.assertEqual(tolken.within(entries, 60), [["b.txt", 1, None]])
        self.assertEqual(tolken.within(entries, 5), [])


class Includes(InTempDir):
    def test_follows_quoted_includes_one_level(self):
        write("src/widget.cpp", '#include "util.h"\n#include "widget.h"\n#include <vector>\n'
                                '#include "util/helpers.h"\n#include "missing.h"\n  #  include "widget.h"\n')
        write("src/widget.h", '#include "deeper.h"\n')
        write("src/util.h", "u\n")
        write("src/deeper.h", "d\n")
        write("include/util/helpers.h", "h\n")
        self.assertEqual(tolken.includes([["src/widget.cpp", 5, 9]]), [
            ["src/util.h", 1, None], ["include/util/helpers.h", 1, None], ["src/widget.h", 1, None]])

    def test_pinned_files_are_not_repeated(self):
        write("a.cpp", '#include "a.h"\n')
        write("a.h", "x\n")
        self.assertEqual(tolken.includes([["a.cpp", 1, None], ["a.h", 1, None]]), [])


class Edits(InTempDir):
    def test_parse_plain_fenced_and_several(self):
        answer = (
            "Change it:\n\nsrc/a.py\n<<<<<<< SEARCH\nold\nlines\n=======\nnew\n>>>>>>> REPLACE\n"
            "and\n`src/a.py`\n```python\n<<<<<<< SEARCH\nx = 1\n=======\n>>>>>>> REPLACE\n```\n"
            "new.txt\n<<<<<<< SEARCH\n=======\nhello\n>>>>>>> REPLACE\n")
        self.assertEqual(tolken.parse_edits(answer), [
            ("src/a.py", "old\nlines", "new"),
            ("src/a.py", "x = 1", ""),
            ("new.txt", "", "hello")])

    def test_blocks_without_a_path_line_are_for_the_file_before(self):
        block = "<<<<<<< SEARCH\n{0}\n=======\n{1}\n>>>>>>> REPLACE\n"
        answer = ("FILE: a.py\n" + block.format("one", "1") + block.format("two", "2")
                  + "FILE: b.py\n```python\n" + block.format("x", "y") + "```\n```python\n" + block.format("p", "q")
                  + "```\n")
        self.assertEqual(tolken.parse_edits(answer), [("a.py", "one", "1"), ("a.py", "two", "2"),
                                                      ("b.py", "x", "y"), ("b.py", "p", "q")])
        self.assertEqual(tolken.parse_edits(block.format("one", "1")), [("", "one", "1")])  # no file named at all

    def test_a_block_left_open_is_dropped_and_not_run_into_the_next(self):
        good = "FILE: b.py\n<<<<<<< SEARCH\nx\n=======\ny\n>>>>>>> REPLACE\n"
        for broken in ("FILE: a.py\n<<<<<<< SEARCH\nold\n=======\nnew\n",  # no end
                       "FILE: a.py\n<<<<<<< SEARCH\nold\n>>>>>>> REPLACE\n"):  # no =======
            self.assertEqual(tolken.parse_edits(broken + good), [("b.py", "x", "y")], broken)
        write("a.py", "old\n")
        write("b.py", "x\n")
        session = tolken.Session(mock.Mock())
        session.approve = "auto"
        unread = ("1 edit block(s) could not be read and were ignored: "
                  "1 with no ======= line between the old and the new lines")
        self.assertEqual(session.apply(broken + good), ({"b.py": "applied"}, [
            f"{unread}. Write each change like this:\n{tolken.FORM}"], [], None))  # the model is shown the form again
        session.ui.note.assert_any_call(unread, "bad")
        self.assertIn(tolken.FORM, tolken.RULES)
        self.assertEqual((read_bytes("a.py"), read_bytes("b.py")), (b"old\n", b"y\n"))

    def test_an_unread_block_is_told_by_what_it_lacks(self):
        good = "FILE: b.py\n<<<<<<< SEARCH\nx\n=======\ny\n>>>>>>> REPLACE\n"
        divider, end = "no ======= line between the old and the new lines", "no >>>>>>> REPLACE line at its end"
        for broken, reason in (("<<<<<<< SEARCH\nold\n>>>>>>> REPLACE\n", divider),
                               ("<<<<<<< SEARCH\nold\n====\nnew\n>>>>>>> REPLACE\n", divider),
                               ("<<<<<<< SEARCH\nold\n======= REPLACE\nnew\n>>>>>>> REPLACE\n", divider),
                               ("<<<<<<< SEARCH\nold\n>>>>>>> REPLACE\nnew\n>>>>>>> REPLACE\n", divider),
                               ("<<<<<<< SEARCH a.py\nold\n=======\nnew\n>>>>>>> REPLACE\n",
                                "text after <<<<<<< SEARCH on its line"),
                               ("<<<<<<< SEARCH\nold\n=======\nnew\n", end)):
            self.assertEqual(tolken.unread_blocks("FILE: a.py\n" + broken + good), [reason], broken)
        self.assertEqual(tolken.unread_blocks(good + "FILE: a.py\n<<<<<<< SEARCH\none\n=======\n1\n=======\n"), [])
        session = tolken.Session(mock.Mock())
        _, problems, _, _ = session.apply("<<<<<<< SEARCH\na\n>>>>>>> REPLACE\n<<<<<<< SEARCH\nb\n>>>>>>> REPLACE\n"
                                          "<<<<<<< SEARCH\nc\n=======\nd\n" + good.replace("b.py", "../b.py"))
        self.assertTrue(problems[0].startswith(f"3 edit block(s) could not be read and were ignored: 2 with {divider}; "
                                               f"1 with {end}. "), problems[0])

    def test_a_second_divider_ends_a_block_that_has_no_end_marker(self):
        answer = ("FILE: a.py\n<<<<<<< SEARCH\none\n=======\n1\n=======\n"
                  "FILE: b.py\n<<<<<<< SEARCH\ntwo\n=======\n2\n=======")
        self.assertEqual(tolken.parse_edits(answer), [("a.py", "one", "1"), ("b.py", "two", "2")])

    def test_an_end_marker_before_the_divider_is_dropped(self):
        answer = "FILE: a.py\n<<<<<<< SEARCH\none\n>>>>>>> REPLACE\n=======\n1\n>>>>>>> REPLACE\n"
        self.assertEqual(tolken.parse_edits(answer), [("a.py", "one", "1")])

    def test_a_divider_line_in_the_new_text_is_kept_when_the_block_ends_with_its_marker(self):
        answer = "FILE: a.md\n<<<<<<< SEARCH\nTitle\n=======\nHeading\n=======\ntext\n>>>>>>> REPLACE\n"
        self.assertEqual(tolken.parse_edits(answer), [("a.md", "Title", "Heading\n=======\ntext")])

    def test_block_path_drops_labels_and_marks(self):
        for line in ("src/a.py", "FILE: src/a.py", "**File path:** `src/a.py`", "FILE_PATH: src\\a.py",
                     "### path = src/a.py", "`src/a.py`:"):
            self.assertEqual(tolken.block_path(line), "src/a.py", line)
        for line in ("FILE: <path>", "FILE:", "``` "):
            self.assertEqual(tolken.block_path(line), "", line)

    def test_block_path_drops_a_first_folder_named_like_the_project(self):
        folder = os.path.basename(os.getcwd())
        self.assertEqual(tolken.block_path(f"FILE: {folder}/roman.py"), "roman.py")
        self.assertEqual(tolken.block_path(f"FILE: {folder}"), folder)
        os.mkdir(folder)  # now the project has such a folder, so the path means it
        self.assertEqual(tolken.block_path(f"FILE: {folder}/roman.py"), f"{folder}/roman.py")

    def test_edits_outside_the_project_are_refused(self):
        notes, ui = [], mock.Mock()
        ui.note = lambda text, kind="info": notes.append((kind, text))
        ui.confirm.return_value = True
        outside = os.path.join(os.path.dirname(os.getcwd()), "zzz_outside.py").replace("\\", "/")
        inner = os.path.abspath("inner.py").replace("\\", "/")
        new = "FILE: {}\n<<<<<<< SEARCH\n=======\nx\n>>>>>>> REPLACE\n"
        changed, problems, _, _ = tolken.Session(ui).apply(new.format("../up.py") + new.format(outside)
                                                            + new.format(inner))
        self.assertEqual(problems, ["could not edit ../up.py: it is outside the project folder",
                                    f"could not edit {outside}: it is outside the project folder"])
        self.assertFalse(os.path.exists("../up.py") or os.path.exists(outside))
        self.assertEqual((changed, read_bytes("inner.py")), ({inner: "applied"}, b"x\n"))

    def test_edit_without_a_real_path_is_refused(self):
        notes, ui = [], mock.Mock()
        ui.note = lambda text, kind="info": notes.append((kind, text))
        answer = "FILE: <path>\n<<<<<<< SEARCH\n=======\nhello\n>>>>>>> REPLACE\n"
        with mock.patch.object(tolken, "chat", lambda *_: answer), \
                mock.patch.object(tolken, "count", lambda *_: 10):
            tolken.Session(ui, 8192).send("zzz")
        self.assertIn(("bad", "could not apply an edit: the model did not say which file it is for"), notes)
        ui.confirm.assert_not_called()
        self.assertEqual(os.listdir("."), [])

    def test_apply_exact(self):
        self.assertEqual(tolken.apply_edit("a\nb\nc", "b", "B\nB2"), "a\nB\nB2\nc")

    def test_apply_ignoring_indentation(self):
        self.assertEqual(tolken.apply_edit("if x:\n    y = 1\n", "y = 1", "    y = 2"),
                         "if x:\n    y = 2\n")

    def test_apply_ignoring_indentation_indents_the_new_lines_as_found(self):
        code = "def f():\n    if x:\n        a = 1\n    return a\n"
        self.assertEqual(tolken.apply_edit(code, "if x:\n    a = 1", "if x:\n    a = 10\n\n    b = 2"),
                         "def f():\n    if x:\n        a = 10\n\n        b = 2\n    return a\n")
        self.assertEqual(tolken.apply_edit("a = 1\n", "    a = 1", "    a = 2\n    b = 3"), "a = 2\nb = 3\n")

    def test_a_failed_edit_says_why(self):
        self.assertEqual(tolken.edit_problem("a\nb\na\n", "a"),
                         "its SEARCH text matches 2 places; add lines around it so that it matches one")
        self.assertEqual(tolken.edit_problem("a\nb\n", "missing"), "its SEARCH text is not in the file")
        code = "\n".join(f"line {i}" for i in range(1, 21)) + "\ndef total(items):\n    return sum(items)\n"
        self.assertEqual(tolken.edit_problem(code, "def totals(items):\n    return sum(item)"),
                         "its SEARCH text is not in the file; the nearest lines (19-23) are:\n"
                         "line 19\nline 20\ndef total(items):\n    return sum(items)\n")

    def test_apply_deletion_removes_the_lines(self):
        self.assertEqual(tolken.apply_edit("a\nb\nc", "b", ""), "a\nc")

    def test_apply_unique_part_of_a_line(self):
        self.assertEqual(tolken.apply_edit("x = foo(1)\n", "foo(1)", "bar(2)"), "x = bar(2)\n")

    def test_apply_rejects_ambiguous_and_missing(self):
        self.assertIsNone(tolken.apply_edit("a\nb\na\n", "a", "z"))
        self.assertIsNone(tolken.apply_edit("a\n  b\nb\n", "b ", "z"))
        self.assertIsNone(tolken.apply_edit("a\nb\n", "missing", "z"))

    def test_edit_file_keeps_crlf(self):
        write("a.txt", "one\r\ntwo\r\n")
        with mock.patch("builtins.input", return_value="y"):
            tolken.edit_file("a.txt", [("two", "2")])
        self.assertEqual(read_bytes("a.txt"), b"one\r\n2\r\n")

    def test_edit_file_keeps_lf_and_applies_blocks_in_order(self):
        write("a.txt", "one\ntwo\n")
        with mock.patch("builtins.input", return_value="y"):
            tolken.edit_file("a.txt", [("one", "1"), ("1", "uno")])
        self.assertEqual(read_bytes("a.txt"), b"uno\ntwo\n")

    def test_a_divider_line_of_the_file_is_part_of_the_old_lines(self):
        write("a.h", "a\n};\n=======\nb\n};\nc\n")  # a ======= line got into the file, and }; matches two places
        for path, old, new in tolken.parse_edits("FILE: a.h\n<<<<<<< SEARCH\n};\n=======\nb\n=======\n};\n"
                                                 ">>>>>>> REPLACE\n"):
            self.assertEqual(tolken.edit_file(path, [(old, new)], auto=True), (True, []))
        self.assertEqual(read_bytes("a.h"), b"a\n};\n};\nc\n")

    def test_the_last_divider_whose_old_lines_match_divides_the_block(self):
        text = "Title\n=======\ntext\n"
        self.assertEqual(tolken.reading(text, "Title", "text\n=======\nNew\n=======\ntext"),
                         ("Title\n=======\ntext", "New\n=======\ntext"))
        self.assertEqual(tolken.reading(text, "text", "Heading\n=======\nmore"), ("text", "Heading\n=======\nmore"))

    def test_new_lines_given_twice_around_a_divider_are_written_once(self):
        write("a.h", "one\ntwo\n")
        for path, old, new in tolken.parse_edits("FILE: a.h\n<<<<<<< SEARCH\none\n=======\n1\nuno\n=======\n1\nuno\n"
                                                 ">>>>>>> REPLACE\n"):
            self.assertEqual(tolken.edit_file(path, [(old, new)], auto=True), (True, []))
        self.assertEqual(read_bytes("a.h"), b"1\nuno\ntwo\n")
        for new in ("=======", "\n=======\n"):  # nothing is given twice: the line is the new text
            self.assertEqual(tolken.reading("Title\n-------\n", "-------", new), ("-------", new))

    def test_declined_or_unmatched_edit_leaves_file_alone(self):
        write("a.txt", "one\r\ntwo\r\n")
        with mock.patch("builtins.input", return_value="n"):
            tolken.edit_file("a.txt", [("two", "2")])
        with mock.patch("builtins.input", side_effect=AssertionError("must not ask")):
            tolken.edit_file("a.txt", [("three", "3"), ("", "x")])
            tolken.edit_file("missing.txt", [("a", "b")])
        self.assertEqual(read_bytes("a.txt"), b"one\r\ntwo\r\n")
        self.assertFalse(os.path.exists("missing.txt"))

    def test_create_file(self):
        with mock.patch("builtins.input", return_value="y"):
            tolken.edit_file("new/b.txt", [("", "hello")])
        self.assertEqual(read_bytes("new/b.txt"), b"hello\n")

    def test_deletions_are_read_from_delete_lines(self):
        answer = ("I will remove them.\nDELETE: src/a.py, `tests\\b.py`\nDELETE: <path>\nDELETE: src/a.py\n"
                  "Do not DELETE: c.py\n")
        self.assertEqual(tolken.deletions(answer), ["src/a.py", "tests/b.py"])
        self.assertEqual(tolken.deletions("Nothing needs deleting."), [])

    def test_delete_file_asks_first_and_stays_inside_the_project(self):
        notes, ui = [], mock.Mock()
        ui.note = lambda text, kind="info": notes.append((kind, text))
        write("a.txt", "one\r\ntwo\r\n")
        write("b.txt", "keep\n")
        os.makedirs("folder")
        outside = "outside_" + os.path.basename(os.getcwd()) + ".txt"
        write(os.path.join("..", outside), "x\n")
        self.addCleanup(os.remove, os.path.join(os.path.dirname(os.getcwd()), outside))
        ui.confirm.return_value = True
        tolken.delete_file("a.txt", ui)
        ui.confirm.assert_called_once_with("a.txt", "one\ntwo\n", None)
        self.assertFalse(os.path.exists("a.txt"))
        ui.confirm.return_value = False
        tolken.delete_file("b.txt", ui)
        self.assertTrue(os.path.exists("b.txt"))
        ui.confirm.reset_mock()
        for path in ("missing.txt", "folder", "../" + outside):
            tolken.delete_file(path, ui)
        ui.confirm.assert_not_called()
        self.assertTrue(os.path.exists(os.path.join("..", outside)))
        self.assertEqual(notes, [
            ("good", "deleted a.txt"), ("info", "kept b.txt"),
            ("bad", "could not delete missing.txt: there is no such file"),
            ("bad", "could not delete folder: there is no such file"),
            ("bad", f"could not delete ../{outside}: it is outside the project folder")])

    def test_the_plain_prompt_asks_before_deleting(self):
        write("a.txt", "one\ntwo\n")
        with mock.patch("builtins.input", return_value="n") as asked:
            tolken.delete_file("a.txt")
        asked.assert_called_once_with("Delete a.txt? [y/N, or what to do instead] ")
        self.assertIn("a.txt: 2 lines", self.printed.getvalue())
        self.assertTrue(os.path.exists("a.txt"))
        with mock.patch("builtins.input", return_value="y"):
            tolken.delete_file("a.txt")
        self.assertFalse(os.path.exists("a.txt"))

    def test_the_model_can_delete_and_edit_in_one_answer(self):
        write("old.txt", "x\n")
        write("a.txt", "one\n")
        ui = mock.Mock()
        ui.confirm.return_value = True
        answer = "FILE: a.txt\n<<<<<<< SEARCH\none\n=======\n1\n>>>>>>> REPLACE\nDELETE: old.txt\n"
        with mock.patch.object(tolken, "chat", lambda *_: answer), \
                mock.patch.object(tolken, "count", lambda *_: 10):
            tolken.Session(ui, 8192).send("zzz tidy up")
        self.assertEqual((read_bytes("a.txt"), os.path.exists("old.txt")), (b"1\n", False))
        self.assertIn("DELETE: <path>", tolken.RULES)

    def test_in_auto_mode_every_change_is_made_and_shown_without_asking(self):
        write("old.txt", "a\n")
        write("gone.txt", "b\n")
        ui = mock.Mock()
        session = tolken.Session(ui)
        session.approve = "auto"
        answer = ("FILE: old.txt\n<<<<<<< SEARCH\na\n=======\nA\n>>>>>>> REPLACE\n"
                  "FILE: new.txt\n<<<<<<< SEARCH\n=======\nfresh\n>>>>>>> REPLACE\n"
                  "DELETE: gone.txt\n")
        self.assertEqual(session.apply(answer),
                         ({"old.txt": "applied", "new.txt": "applied", "gone.txt": "deleted"}, [], [], None))
        ui.confirm.assert_not_called()
        self.assertEqual([call.args for call in ui.show.call_args_list],
                         [("old.txt", "a\n", "A\n"), ("new.txt", "", "fresh\n"), ("gone.txt", "b\n", None)])
        self.assertEqual((read_bytes("old.txt"), read_bytes("new.txt"), os.path.exists("gone.txt")),
                         (b"A\n", b"fresh\n", False))

    def test_a_file_that_cannot_be_written_or_deleted_is_a_problem_and_the_rest_goes_on(self):
        os.mkdir("pkg")
        write("locked.txt", "x\n")
        write("a.txt", "one\n")
        session = tolken.Session(mock.Mock())
        session.approve = "auto"
        answer = ("FILE: pkg\n<<<<<<< SEARCH\n=======\nhello\n>>>>>>> REPLACE\n"
                  "FILE: a.txt\n<<<<<<< SEARCH\none\n=======\n1\n>>>>>>> REPLACE\n"
                  "DELETE: locked.txt\n")
        with mock.patch.object(tolken.os, "remove", side_effect=PermissionError(13, "Permission denied")):
            changed, problems, declined, comment = session.apply(answer)
        self.assertEqual((changed, declined, comment), ({"a.txt": "applied"}, [], None))
        self.assertEqual(len(problems), 2)
        self.assertTrue(problems[0].startswith("could not edit pkg: "), problems[0])  # a folder, not a file
        self.assertEqual(problems[1], "could not delete locked.txt: Permission denied")
        self.assertEqual(read_bytes("a.txt"), b"1\n")

    def test_tolkens_own_lines_inside_an_edit_block_are_the_files_text(self):
        write("keep.py", "x\n")
        write("other.py", "y\n")
        ui, seen = mock.Mock(), []
        text = "DELETE: keep.py\nRUN: python -m pytest\nNEED: other.py\n"
        answer = f"FILE: NOTES.md\n<<<<<<< SEARCH\n=======\n{text}>>>>>>> REPLACE\nDONE\n"

        def chat(messages, *_):
            seen.append(messages)
            return answer

        with mock.patch.object(tolken, "chat", chat), mock.patch.object(tolken, "count", lambda *_: 10), \
                mock.patch.object(tolken, "run_command") as ran:
            session = tolken.Session(ui, 8192)
            session.approve = "auto"
            session.send("zzz write the notes")
        self.assertEqual(len(seen), 1)  # no second call to show other.py
        self.assertTrue(os.path.exists("keep.py"))
        ran.assert_not_called()
        ui.allow.assert_not_called()
        self.assertEqual(read_bytes("NOTES.md"), text.encode())

    def test_the_plain_prompt_shows_a_change_it_makes_at_once(self):
        write("a.txt", "one\n")
        out = io.StringIO()
        with mock.patch("builtins.input", side_effect=AssertionError("asked")), contextlib.redirect_stdout(out):
            self.assertEqual(tolken.edit_file("a.txt", [("one", "two")], tolken.PLAIN, auto=True), (True, []))
        self.assertIn("-one\n+two", out.getvalue())
        self.assertEqual(read_bytes("a.txt"), b"two\n")

    def test_an_empty_block_for_an_existing_file_changes_nothing(self):
        write("tests/a.cpp", "int main() {}\n")
        ui = mock.Mock()
        ui.confirm.return_value = True
        empty = "FILE: tests/a.cpp\n<<<<<<< SEARCH\n=======\n>>>>>>> REPLACE\n"
        told = ("could not apply an edit to tests/a.cpp: an empty block changes nothing; "
                "to delete the file, write DELETE: tests/a.cpp")
        self.assertEqual(tolken.Session(ui).apply(empty), ({}, [told], [], None))
        ui.confirm.assert_not_called()
        self.assertTrue(os.path.exists("tests/a.cpp"))
        # Beside a DELETE: line for the same file, only the DELETE: line deletes it.
        self.assertEqual(tolken.Session(ui).apply(empty + "DELETE: tests/a.cpp\n"),
                         ({"tests/a.cpp": "deleted"}, [told], [], None))
        ui.confirm.assert_called_once_with("tests/a.cpp", "int main() {}\n", None)


class Undo(InTempDir):
    def session(self, *answers):
        """A session in "auto" whose model gives answers in turn; each send() takes the next one."""
        session, queue = tolken.Session(mock.Mock()), list(answers)
        session.approve = "auto"
        session.model = FakeModel("one")
        session.model.chat = lambda *_, **__: queue.pop(0)
        return session

    def test_undo_puts_back_edited_created_and_deleted_files(self):
        write("a.txt", "one\r\n")
        write("gone.txt", "bye\n")
        session = self.session("FILE: a.txt\n<<<<<<< SEARCH\none\n=======\n1\n>>>>>>> REPLACE\n"
                               "FILE: new/deep/b.txt\n<<<<<<< SEARCH\n=======\nfresh\n>>>>>>> REPLACE\n"
                               "DELETE: gone.txt\nDONE\n", "ok")
        session.send("zzz change")
        self.assertEqual((read_bytes("a.txt"), os.path.exists("gone.txt")), (b"1\r\n", False))
        session.send("zzz a question that changes nothing")  # undo still covers the message before
        self.assertEqual(session.undo(), ["put back a.txt", "removed new/deep/b.txt, which was new",
                                          "restored gone.txt, which was deleted"])
        self.assertEqual((read_bytes("a.txt"), read_bytes("gone.txt"), os.path.exists("new")),
                         (b"one\r\n", b"bye\n", False))
        self.assertEqual(session.untold, ["the user undid your changes to: a.txt, new/deep/b.txt, gone.txt"])
        self.assertEqual(session.undo(), ["nothing to undo"])

    def test_undo_keeps_a_file_changed_since(self):
        write("a.txt", "one\n")
        session = self.session("FILE: a.txt\n<<<<<<< SEARCH\none\n=======\n1\n>>>>>>> REPLACE\nDONE\n")
        session.send("zzz change")
        write("a.txt", "mine\n")
        self.assertEqual(session.undo(), ["kept a.txt: it has changed since"])
        self.assertEqual((read_bytes("a.txt"), session.untold), (b"mine\n", []))

    def test_clear_forgets_what_undo_would_put_back(self):
        write("a.txt", "one\n")
        session = self.session("FILE: a.txt\n<<<<<<< SEARCH\none\n=======\n1\n>>>>>>> REPLACE\nDONE\n")
        session.send("zzz change")
        session.clear()
        self.assertEqual(session.undo(), ["nothing to undo"])


def pdf_bytes(*pages):
    """A PDF whose pages hold these texts; "" makes a page without text, like a scan."""
    import fitz
    doc = fitz.open()
    for text in pages:
        page = doc.new_page(width=600, height=800)
        if text:
            page.insert_text((50, 100), text)
        else:
            page.draw_rect(fitz.Rect(50, 50, 300, 300), color=(0, 0, 0), fill=(0.5, 0.5, 0.5))
    return doc.tobytes()


def docx_bytes(*paragraphs):
    import zipfile
    body = "".join(f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p>" for text in paragraphs)
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/'
                                              f'wordprocessingml/2006/main"><w:body>{body}</w:body></w:document>')
    return data.getvalue()


def png_bytes(width=20, height=10):
    import fitz
    image = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, width, height), False)
    image.clear_with(120)
    return image.tobytes("png")


def write_bytes(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)


def docx_xml(body):
    """A .docx whose document body is this XML."""
    import zipfile
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("word/document.xml", '<w:document xmlns:w="http://schemas.openxmlformats.org/'
                                              f'wordprocessingml/2006/main"><w:body>{body}</w:body></w:document>')
    return data.getvalue()


class ReadPdf(unittest.TestCase):
    def test_text_pages_give_text_and_pages_without_text_give_images(self):
        import base64
        import documents
        import fitz
        result = documents.read_pdf(pdf_bytes("hello pdf", ""))
        self.assertEqual(result["text"], "[page 1]\nhello pdf")
        self.assertEqual([image["page"] for image in result["images"]], [2])
        png = base64.b64decode(result["images"][0]["data"])
        self.assertTrue(png.startswith(b"\x89PNG"))
        image = fitz.Pixmap(png)
        self.assertEqual(max(image.width, image.height), documents.MAX_SIDE)
        self.assertEqual(result["note"], "")

    def test_scanned_pages_beyond_the_limit_are_left_out_with_a_note(self):
        import documents
        with mock.patch.object(documents, "PDF_PAGE_IMAGES", 2):
            result = documents.read_pdf(pdf_bytes("", "", "", "text"))
        self.assertEqual([image["page"] for image in result["images"]], [1, 2])
        self.assertEqual(result["text"], "[page 4]\ntext")
        self.assertIn("1 more", result["note"])


class ReadDocx(unittest.TestCase):
    def test_paragraphs_give_lines_with_tabs_breaks_and_links(self):
        import documents
        result = documents.read_docx(docx_xml(
            "<w:p><w:r><w:t>Hello</w:t></w:r><w:r><w:tab/><w:t>world</w:t></w:r></w:p>"
            "<w:p><w:r><w:t>one</w:t><w:br/><w:t>two</w:t></w:r>"
            "<w:hyperlink><w:r><w:t> link</w:t></w:r></w:hyperlink></w:p>"))
        self.assertEqual(result["text"], "Hello\tworld\none\ntwo link")

    def test_tables_give_a_line_per_row_in_document_order(self):
        import documents
        cell = "<w:tc><w:p><w:r><w:t>{}</w:t></w:r></w:p></w:tc>"
        row = "<w:tr>" + cell + cell + "</w:tr>"
        result = documents.read_docx(docx_xml(
            "<w:p><w:r><w:t>before</w:t></w:r></w:p>"
            "<w:tbl>" + row.format("a", "b") + row.format("c", "d") + "</w:tbl>"
            "<w:p><w:r><w:t>after</w:t></w:r></w:p>"))
        self.assertEqual(result["text"], "before\na | b\nc | d\nafter")

    def test_broken_files_refused(self):
        import documents
        empty_zip = b"PK\x05\x06" + b"\0" * 18  # a zip without word/document.xml
        for data in (b"not a docx", empty_zip, docx_xml("<w:p>")):  # the last has broken XML
            with self.assertRaises(ValueError):
                documents.read_docx(data)


class Documents(InTempDir):
    def test_pdf_and_word_files_are_listed_and_shown_as_their_text(self):
        write_bytes("spec.pdf", pdf_bytes("first page", "second page"))
        write_bytes("notes.docx", docx_bytes("one", "two"))
        write_bytes("shot.png", png_bytes())
        write_bytes("data.bin", b"a\0b")
        write("a.py", "x\n")
        self.assertEqual(tolken.readable_files(), ["a.py", "notes.docx", "shot.png", "spec.pdf"])
        self.assertEqual(tolken.snippet(["notes.docx", 1, None]), "--- notes.docx (lines 1-2 of 2) ---\none\ntwo")
        self.assertEqual(tolken.snippet(["spec.pdf", 1, 2]), "--- spec.pdf (lines 1-2 of 5) ---\n[page 1]\nfirst page")
        with mock.patch("documents.read_pdf", side_effect=AssertionError("read again")):
            tolken.snippet(["spec.pdf", 1, None])  # unchanged: remembered
        self.assertEqual(tolken.includes([["spec.pdf", 1, None]]), [])
        self.assertEqual(tolken.requested("NEED: spec.pdf"), [["spec.pdf", 1, None]])

    def test_a_scanned_pdf_sends_its_pages_without_text_as_images(self):
        write_bytes("scan.pdf", pdf_bytes("", "text"))
        text, images = tolken.contents("scan.pdf")
        self.assertEqual(len(images), 1)
        self.assertIn("[1 page(s) without text, such as scans, are sent as images]", text)
        self.assertEqual(tolken.images_of(["scan.pdf", 1, None]), images)

    def test_without_pymupdf_a_document_says_so(self):
        write_bytes("spec.pdf", pdf_bytes("page"))
        with mock.patch.dict("sys.modules", {"documents": None}):  # importing it fails
            self.assertEqual(tolken.contents("spec.pdf"),
                             ("[this file cannot be read: PyMuPDF is not installed (pip install pymupdf)]", []))
        self.assertIn("page", tolken.contents("spec.pdf")[0])  # not remembered: read once it is installed

    def test_a_file_that_cannot_be_read_says_so(self):
        write_bytes("broken.pdf", b"not a pdf")
        self.assertIn("[this file could not be read:", tolken.snippet(["broken.pdf", 1, None]))

    def test_paths_with_spaces_are_pinned_in_quotes(self):
        write("my docs/a b.txt", "x\n")
        write("c.txt", "y\n")
        self.assertEqual(tolken.parse_pins('see @"my docs/a b.txt" and @c.txt.'),
                         [["my docs/a b.txt", 1, None], ["c.txt", 1, None]])

    def test_an_image_goes_with_the_message_to_a_model_that_can_see(self):
        write_bytes("shot.png", png_bytes())
        model, notes, ui = FakeModel("eye"), [], mock.Mock()
        model.vision = True
        ui.note = lambda text, kind="info": notes.append((kind, text))
        session = tolken.Session(ui)
        session.use(model)
        session.send("zzz what is in @shot.png")
        first = model.seen[0][1]
        self.assertIn("--- shot.png (an image of ", first["content"])
        self.assertEqual(len(first["images"]), 1)
        session.send("zzz and now?")  # the image is in the conversation already: not sent again
        self.assertNotIn("images", model.seen[1][-1])
        self.assertEqual([kind for kind, _ in notes if kind == "warn"], [])

    def test_an_image_is_left_out_for_a_model_that_cannot_see(self):
        write_bytes("shot.png", png_bytes())
        model, notes, ui = FakeModel("blind"), [], mock.Mock()
        ui.note = lambda text, kind="info": notes.append((kind, text))
        session = tolken.Session(ui)
        session.use(model)
        session.send("zzz what is in @shot.png")
        self.assertNotIn("images", model.seen[0][1])
        self.assertNotIn("shot.png (an image", model.seen[0][1]["content"])
        self.assertIn(("warn", "left out shot.png: fake · blind cannot see images"), notes)

    def test_ollama_reading_more_than_was_meant_gives_a_warning(self):
        class Response:
            def __init__(self, prompt_n):
                self.lines = [json.dumps({"message": {"content": "ok"}}).encode(),
                              json.dumps({"done": True, "prompt_eval_count": prompt_n}).encode()]

            def __iter__(self):
                return iter(self.lines)

            def close(self):
                pass

        model, ui = tolken.Ollama("big"), mock.Mock()
        model.size = 8192  # 8,192 less max_out's 2,000 are meant for the prompt
        for prompt_n in (6192, 6193):
            with mock.patch.object(tolken, "post", lambda *_: Response(prompt_n)):
                self.assertEqual(model.chat([{"role": "user", "content": "x" * 100}], ui), "ok")
        ui.note.assert_called_once_with("Ollama read 6,193 prompt tokens, more than the 6,192 meant for it; "
                                        "it may have cut the start of the prompt", "warn")

    def test_ollama_counts_an_image_as_many_tokens(self):
        model = tolken.Ollama("eye")
        messages = [{"role": "user", "content": "x" * 30, "images": ["a", "b"]}]
        self.assertEqual(model.count(messages), 10 + 2 * tolken.IMAGE_TOKENS)


class Commands(InTempDir):
    def test_run_lines_the_allowlist_and_shell_syntax(self):
        answer = "Let me test.\nRUN: `python -m pytest -q`\nRUN:\nRUN: ctest --test-dir build\n"
        self.assertEqual(tolken.commands(answer), ["python -m pytest -q", "ctest --test-dir build"])
        with mock.patch.object(tolken, "RUN", ["python -m pytest", "cmake --build", ""]):
            self.assertTrue(tolken.listed("python -m pytest -q tests/test_a.py"))
            self.assertTrue(tolken.listed("python  -m   pytest"))
            self.assertFalse(tolken.listed("python -m pytest_cov"))  # word by word, not letter by letter
            self.assertFalse(tolken.listed("python -c print(1)"))
            self.assertFalse(tolken.listed("cmake"))
        self.assertTrue(tolken.SHELL.search("python -m pytest && del x"))
        self.assertTrue(tolken.SHELL.search("python -m pytest > out.txt"))
        self.assertTrue(tolken.SHELL.search("build.cmd & echo x"))  # a batch file runs in cmd.exe
        self.assertTrue(tolken.SHELL.search("build.cmd ^& echo x"))
        self.assertTrue(tolken.SHELL.search("build.cmd %PATH%"))
        self.assertFalse(tolken.SHELL.search('python -m pytest -k "a and b"'))
        self.assertIn("These commands are allowed (arguments may follow them): python -m pytest, python -m "
                      "unittest.", tolken.RULES)

    def test_a_command_runs_in_the_project_folder_without_a_shell(self):
        write("here.txt", "x\n")
        code, _, output = tolken.run_command('python -c "import os; print(sorted(os.listdir()))"')
        self.assertEqual((code, output.strip()), (0, "['here.txt']"))
        code, _, output = tolken.run_command('python -c "import sys; sys.stderr.write(\'err\'); sys.exit(3)"')
        self.assertEqual((code, output.strip()), (3, "err"))  # the error output too
        with self.assertRaises(OSError):
            tolken.run_command("no_such_program_zzz --version")

    def test_a_command_that_takes_too_long_is_stopped(self):
        with mock.patch.object(tolken, "RUN_TIMEOUT", 0.5):
            code, seconds, _ = tolken.run_command('python -c "import time; time.sleep(30)"')
        self.assertIsNone(code)
        self.assertLess(seconds, 10)

    def test_a_command_is_stopped_with_the_processes_it_started(self):
        # The child holds the output open: with only the command killed, run_command would wait for the child.
        child = "import subprocess, sys; subprocess.run([sys.executable, '-c', 'import time; time.sleep(30)'])"
        with mock.patch.object(tolken, "RUN_TIMEOUT", 0.5):
            code, seconds, _ = tolken.run_command(f'python -c "{child}"')
        self.assertIsNone(code)
        self.assertLess(seconds, 10)

    def test_a_command_is_stopped_with_the_processes_left_without_a_parent(self):
        # The middle one starts the last and ends, so taskkill /T cannot find the last one through it; the last
        # holds the output open. A build was left so with a compiler it started while it was being stopped.
        write("first.py", "import subprocess, sys, time\n"
                          "subprocess.Popen([sys.executable, 'middle.py'], stdout=sys.stdout)\ntime.sleep(30)\n")
        write("middle.py", "import subprocess, sys\nsubprocess.Popen([sys.executable, 'last.py'], stdout=sys.stdout)\n")
        write("last.py", "import time\ntime.sleep(2)\nopen('alive.txt', 'w').close()\ntime.sleep(30)\n")
        started = time.monotonic()
        with mock.patch.object(tolken, "RUN_TIMEOUT", 1.5):
            code, seconds, _ = tolken.run_command("python first.py")
        self.assertIsNone(code)
        self.assertLess(seconds, 10)
        time.sleep(max(0.0, started + 4 - time.monotonic()))  # past when the last one, still running, would write
        self.assertFalse(os.path.exists("alive.txt"))

    def test_a_process_the_command_left_running_does_not_keep_it_waiting(self):
        # It holds the output open after the command has ended, as mspdbsrv and MSBuild's nodes do after a build.
        write("left.py", "import subprocess, sys\n"
                         "print(subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(15)'], "
                         "stdout=sys.stdout).pid)\n")
        code, seconds, output = tolken.run_command("python left.py")
        self.addCleanup(subprocess.run, ["taskkill", "/F", "/PID", output.strip()] if os.name == "nt"
                        else ["kill", output.strip()], capture_output=True)  # it holds the test's folder
        self.assertEqual(code, 0)
        self.assertLess(seconds, 10)

    def test_ctrl_c_ends_a_running_command(self):
        process = mock.MagicMock(job=None)
        process.poll.side_effect = KeyboardInterrupt
        process.stdout.read1.return_value = b""
        with mock.patch.object(tolken.subprocess, "Popen", return_value=process), \
                mock.patch.object(tolken, "contain", return_value=None), \
                mock.patch.object(tolken, "kill_tree") as killed:
            with self.assertRaises(KeyboardInterrupt):
                tolken.run_command("python x.py")
        killed.assert_called_once_with(process)

    def test_cancel_stops_a_running_command(self):
        session, result = tolken.Session(mock.Mock()), []
        thread = threading.Thread(target=lambda: result.append(
            tolken.run_command('python -c "import time; time.sleep(30)"', session)))
        thread.start()
        deadline = time.time() + 10
        while session.process is None and time.time() < deadline:
            time.sleep(0.01)
        started = time.time()
        session.cancel()
        thread.join(10)
        self.assertFalse(thread.is_alive())
        self.assertLess(time.time() - started, 5)
        self.assertNotEqual(result[0][0], 0)
        self.assertIsNone(session.process)

    def test_clip_keeps_the_start_and_the_end(self):
        text = "\n".join(f"line {i}" for i in range(1, 201))
        clipped = tolken.clip(text, 200)
        self.assertTrue(clipped.startswith("line 1\n"))
        self.assertTrue(clipped.endswith("\nline 200"))
        self.assertIn("lines left out", clipped)
        self.assertLess(len(clipped), 240)
        self.assertEqual(tolken.clip("short", 200), "short")

    def send(self, answers, approve, allowed=True):
        """Send one message to a session whose model gives answers in turn; return the prompts and the ui."""
        prompts, ui = [], mock.Mock()
        ui.allow.return_value = allowed

        def chat(messages, *_):
            prompts.append(messages[-1]["content"])
            return answers.pop(0)

        session = tolken.Session(ui)
        session.approve = approve
        with mock.patch.object(tolken, "chat", chat), mock.patch.object(tolken, "count", lambda *_: 10), \
                mock.patch.object(tolken, "RUN", ["python -c"]):
            session.send("zzz")
        return prompts, ui

    def test_the_edits_come_first_and_the_output_goes_back_to_the_model(self):
        create = "FILE: a.py\n<<<<<<< SEARCH\n=======\nx = 1\n>>>>>>> REPLACE\n"
        prompts, ui = self.send([create + "RUN: python -c \"print(open('a.py').read())\"\n", "done"], "auto")
        self.assertEqual(len(prompts), 2)
        self.assertIn("applied a.py\nran python -c \"print(open('a.py').read())\": exit 0 in ", prompts[1])
        self.assertIn("x = 1", prompts[1].split("ran python")[1])  # it ran after the file was made
        ui.allow.assert_not_called()  # an allowed command in auto
        ui.ran.assert_called_once()

    def test_in_ask_mode_a_command_waits_and_refusing_ends_the_message(self):
        prompts, ui = self.send(['RUN: python -c "print(1)"\n', "never"], "ask", allowed=False)
        ui.allow.assert_called_once_with('python -c "print(1)"')
        self.assertEqual(len(prompts), 1)
        ui.ran.assert_not_called()

    def test_refusing_a_command_with_what_to_do_instead_goes_on(self):
        prompts, ui = self.send(['RUN: python -c "print(1)"\n', "ok"], "ask", allowed="run the tests instead")
        self.assertEqual(len(prompts), 2)
        self.assertTrue(prompts[1].startswith('the user did not let python -c "print(1)" run. '
                                              "Instead, the user said: run the tests instead\n"))
        ui.ran.assert_not_called()

    def test_a_command_not_allowed_waits_even_in_auto(self):
        prompts, ui = self.send(["RUN: pip list\n", "never"], "auto", allowed=False)
        ui.allow.assert_called_once_with("pip list")
        self.assertEqual(len(prompts), 1)

    def test_shell_syntax_is_refused_and_the_model_told(self):
        prompts, ui = self.send(['RUN: python -c "print(1)" && echo hi\n', "ok"], "auto")
        ui.allow.assert_not_called()
        self.assertIn("shell syntax", prompts[1])

    def test_an_allowed_command_with_a_single_ampersand_is_refused(self):
        prompts, ui = self.send(['RUN: python -c "print(1)" & echo hi\n', "ok"], "auto")
        ui.allow.assert_not_called()
        ui.ran.assert_not_called()
        self.assertIn("could not run", prompts[1])

    def test_two_answers_that_only_run_end_the_message(self):
        prompts, _ = self.send(['RUN: python -c "print(1)"\n', 'RUN: python -c "print(2)"\n', "never"], "auto")
        self.assertEqual(len(prompts), 2)


class Prompt(InTempDir):
    def setUp(self):
        super().setUp()
        write("a.py", "\n".join(f"line{i}" for i in range(1, 101)) + "\n")
        write("b.py", "bee\n")
        self.tokens = lambda messages: sum(len(m["content"]) for m in messages) // 4  # one token per 4 characters
        self.base = self.tokens(tolken.build([], "q", [])) + tolken.MARGIN  # smallest prompt

    def test_code_comes_right_after_the_system_prompt(self):
        first = tolken.build([["b.py", 1, None]], "q1", [])
        self.assertEqual([m["role"] for m in first], ["system", "user"])
        self.assertEqual(first[1]["content"], "--- b.py (lines 1-1 of 1) ---\nbee\n\nq1")
        later = tolken.build([["b.py", 1, None]], "q2", [("q1", "a1")])
        self.assertEqual([m["content"] for m in later[1:]],
                         ["--- b.py (lines 1-1 of 1) ---\nbee\n\nq1", "a1", "q2"])
        longer = tolken.build([["b.py", 1, None]], "q3", [("q1", "a1"), ("q2", "a2")])
        self.assertEqual([m["content"] for m in longer[1:]],
                         ["--- b.py (lines 1-1 of 1) ---\nbee\n\nq1", "a1", "q2", "a2", "q3"])
        self.assertEqual(tolken.build([], "q", [])[1]["content"], tolken.NO_CODE + "\n\nq")
        self.assertEqual(tolken.build([], "q", [], "MAP")[0]["content"], tolken.RULES + "\n\nMAP")

    def test_fit_keeps_everything_when_it_fits(self):
        ctx = [["a.py", 1, None], ["b.py", 1, None]]
        messages, used, history = tolken.fit(ctx, "q", [("q0", "a0")], 10_000, self.tokens)
        self.assertEqual(len(ctx), 2)
        self.assertEqual(history, [("q0", "a0")])
        self.assertEqual(used, self.tokens(messages) + tolken.MARGIN)

    def test_fit_drops_least_important_first(self):
        ctx = [["a.py", 1, None], ["b.py", 1, None]]
        _, used, _ = tolken.fit(ctx, "q", [], self.base + 20, self.tokens)
        self.assertEqual(ctx, [["b.py", 1, None]])
        self.assertLessEqual(used, self.base + 20)

    def test_fit_shortens_a_single_large_entry(self):
        ctx = [["a.py", 1, None]]
        _, used, _ = tolken.fit(ctx, "q", [], self.base + 60, self.tokens)
        self.assertEqual(ctx[0][:2], ["a.py", 1])
        self.assertTrue(1 <= ctx[0][2] < 100)
        self.assertLessEqual(used, self.base + 60)

    def test_fit_drops_earlier_exchanges_last_oldest_first_then_gives_up(self):
        ctx = [["b.py", 1, None]]
        _, _, history = tolken.fit(ctx, "q", [("q0", "a" * 400), ("q1", "a1")], self.base + 12, self.tokens)
        self.assertEqual((ctx, history), ([], [("q1", "a1")]))
        _, _, history = tolken.fit([], "q", [("q0", "a" * 400)], self.base + 5, self.tokens)
        self.assertEqual(history, [])
        self.assertIsNone(tolken.fit([], "q" * 400, [], self.base + 5, self.tokens))

    def test_recent_keeps_the_newest_exchanges_that_fit(self):
        history = [("q1", "a" * 50), ("q2", "b" * 20), ("q3", "c" * 30)]
        self.assertEqual(tolken.recent(history, 1000), history)
        self.assertEqual(tolken.recent(history, 60), history[1:])  # 32 + 22 fit, then 52 more do not
        self.assertEqual(tolken.recent(history, 10), [("q3", "c" * 10)])  # the newest, cut to fit
        self.assertEqual(tolken.recent([], 10), [])


class Rounds(InTempDir):
    """The file-request loop in main(), with the model replaced by canned answers."""

    EDIT = "FILE: {0}\n<<<<<<< SEARCH\n{1}\n=======\n{2}\n>>>>>>> REPLACE\n"

    def run_main(self, answers, n_ctx=8192, replies=(), inputs=None, during=None):
        """Send one message (or the messages and replies in inputs); return the prompt text of every model call.

        replies answer the plain prompt's questions about edits, in turn. The last
        user message of every call is kept in self.sent, and the messages of every
        call in self.prompts. during(number) runs while call number is answered.
        """
        calls, self.sent, self.prompts = [], [], []

        def chat(messages, *_):
            calls.append("\n\n".join(m["content"] for m in messages[1:]))
            self.sent.append(messages[-1]["content"])
            self.prompts.append([dict(m) for m in messages])
            if during:
                during(len(calls))
            if isinstance(answers[len(calls) - 1], Exception):
                raise answers[len(calls) - 1]
            return answers[len(calls) - 1]

        info = {"default_generation_settings": {"n_ctx": n_ctx}, "model_path": "demo.gguf"}
        with mock.patch.object(tolken, "chat", chat), \
                mock.patch.object(tolken, "props", lambda url: info), \
                mock.patch.object(tolken, "SERVERS", ["http://localhost:8080"]), \
                mock.patch.object(tolken, "count", lambda messages, url: sum(len(m["content"]) for m in messages) // 4), \
                mock.patch("builtins.input", side_effect=[*(inputs or ["zzz question", *replies]), EOFError]), \
                mock.patch.object(tolken.sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="utf-8")):
            tolken.main()
        return calls

    def continues(self, number):
        """Whether call number's prompt is the one before, its answer, and one new message."""
        before, now = self.prompts[number - 2], self.prompts[number - 1]
        return len(now) == len(before) + 2 and now[:len(before)] == before and now[-2]["role"] == "assistant"

    def test_requests_continue_while_the_files_fit(self):
        for name in ("a.py", "b.py"):
            write(name, f"body of {name}\n")
        calls = self.run_main(["NEED: a.py", "NEED: b.py", "done"])
        self.assertEqual(len(calls), 3)
        self.assertIn(tolken.NO_CODE, calls[0])
        self.assertIn("body of a.py", calls[1])
        self.assertNotIn("body of b.py", calls[1])
        self.assertIn("body of a.py", calls[2])
        self.assertIn("body of b.py", calls[2])

    def test_requests_are_not_capped(self):
        for i in range(7):
            write(f"f{i}.py", "x\n")
        self.assertEqual(len(self.run_main([f"NEED: f{i}.py" for i in range(7)] + ["done"])), 8)

    def test_after_its_edits_the_model_goes_on_when_it_asks(self):
        write("a.py", "old a\n")
        calls = self.run_main([self.EDIT.format("a.py", "old a", "new a") + "CONTINUE", "done"], replies=["y"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(read_bytes("a.py"), b"new a\n")
        self.assertIn("zzz question", calls[1])
        self.assertTrue(self.continues(2))  # the edited file is shown as it is now, after the answer that changed it
        self.assertEqual(self.sent[1], "--- a.py (lines 1-1 of 1) ---\nnew a\n\napplied a.py\n" + tolken.GO_ON)

    def test_after_an_edit_only_the_changed_parts_are_shown_again(self):
        write("a.py", "\n".join(f"line{i}" for i in range(1, 201)) + "\n")
        self.run_main([self.EDIT.format("a.py", "line100", "LINE100") + "CONTINUE",
                       self.EDIT.format("a.py", "line150", "") + "CONTINUE", "done"],
                      inputs=["zzz change @a.py", "y", "y"])
        self.assertTrue(self.continues(2) and self.continues(3))
        self.assertTrue(self.sent[1].startswith(
            "--- a.py (changed parts of its 200 lines; the rest is as shown before) ---\nlines 90-110 (were 90-110):\n"
            + "\n".join(f"line{i}" for i in range(90, 100)) + "\nLINE100\nline101\n"))
        self.assertNotIn("line50\n", self.sent[1])
        self.assertIn("lines 140-159 (were 140-160):\n", self.sent[2])  # a deleted line

    def test_a_file_found_by_search_is_shown_whole_after_an_edit_lengthens_it(self):
        write("a.py", "def price():\n    return 1\n")
        edit = self.EDIT.format("a.py", "    return 1", "    tax = 2\n    return 1 + tax")
        self.run_main([edit + "CONTINUE", "done", "ok"], inputs=["zzz what is the price", "y", "zzz again"])
        self.assertIn("--- a.py (lines 1-2 of 2) ---", self.sent[0])  # found by the search, as a line range
        self.assertIn("--- a.py (lines 1-3 of 3) ---\ndef price():\n    tax = 2\n    return 1 + tax", self.sent[1])
        self.assertNotIn("a.py", self.sent[2])  # shown whole already

    def test_a_file_edited_at_the_end_of_a_message_is_shown_whole_with_the_next(self):
        write("a.py", "def price():\n    return 1\n")
        edit = self.EDIT.format("a.py", "    return 1", "    tax = 2\n    return 1 + tax")
        self.run_main([edit + "DONE", "ok"], inputs=["zzz what is the price", "y", "zzz again"])
        self.assertIn("--- a.py (lines 1-3 of 3) ---\ndef price():\n    tax = 2\n    return 1 + tax", self.sent[1])

    def test_a_small_file_that_changed_is_shown_whole(self):
        write("b.py", "one\ntwo\nthree\n")
        self.run_main([self.EDIT.format("b.py", "two", "2") + "CONTINUE", "done"], inputs=["zzz change @b.py", "y"])
        self.assertTrue(self.sent[1].startswith("--- b.py (lines 1-3 of 3) ---\none\n2\nthree\n"))

    def test_edits_beside_a_file_request_are_applied(self):
        write("a.py", "old a\n")
        write("b.py", "body of b\n")
        calls = self.run_main([self.EDIT.format("a.py", "old a", "new a") + "NEED: b.py", "done"], replies=["y"])
        self.assertEqual(read_bytes("a.py"), b"new a\n")
        self.assertEqual(len(calls), 2)
        self.assertIn("body of b", calls[1])

    def test_edits_ending_with_done_end_the_message(self):
        for done in ("DONE", "**DONE**"):
            write("a.py", "old a\n")
            calls = self.run_main([self.EDIT.format("a.py", "old a", "new a") + done, "never"], replies=["y"])
            self.assertEqual(len(calls), 1, done)
            self.assertEqual(read_bytes("a.py"), b"new a\n")

    def test_edits_without_done_get_one_more_call(self):
        write("a.py", "old a\n")
        calls = self.run_main([self.EDIT.format("a.py", "old a", "new a") + "Next I will look at b.py.", "Done.",
                               "never"], replies=["y"])
        self.assertEqual(len(calls), 2)  # "Done." changes nothing, so the message ends
        self.assertEqual(self.sent[1], "--- a.py (lines 1-1 of 1) ---\nnew a\n\napplied a.py\n" + tolken.GO_ON)

    def test_continue_is_read_with_markdown_and_in_any_case(self):
        for line in ("**CONTINUE**", "Continue.", "`CONTINUE`"):
            self.assertEqual(len(self.run_main(["Plan first.\n" + line, "Planned.", "never"])), 2, line)

    def test_a_sentence_that_starts_with_continue_is_not_the_marker(self):
        self.assertEqual(len(self.run_main(["Continue using the old API until v2 ships.", "never"])), 1)

    def test_ctrl_c_before_an_answer_arrives_goes_back_to_the_prompt(self):
        def interrupt(number):
            if number == 1:
                raise KeyboardInterrupt

        try:
            calls = self.run_main(["never", "ok"], inputs=["zzz one", "zzz two"], during=interrupt)
        except KeyboardInterrupt:
            self.fail("Ctrl+C ended tolken")
        self.assertEqual(len(calls), 2)

    def test_the_model_is_told_what_it_changed_earlier_in_the_task(self):
        for name in ("a.py", "b.py", "c.py"):
            write(name, f"old {name}\n")
        self.run_main([self.EDIT.format(name, f"old {name}", f"new {name}") for name in ("a.py", "b.py", "c.py")]
                      + ["DONE", "never"], replies=["y"] * 3)
        self.assertNotIn("Changed earlier", self.sent[1])
        self.assertTrue(self.sent[2].endswith("applied b.py\nChanged earlier in this task: a.py.\n" + tolken.GO_ON))
        self.assertTrue(self.sent[3].endswith("applied c.py\nChanged earlier in this task: a.py, b.py.\n"
                                              + tolken.GO_ON))

    def test_a_full_window_drops_the_files_already_changed_first_and_does_not_stop_the_work(self):
        for i in range(1, 5):  # about 7,800 characters each: the four do not fit an 8,192-token window together
            write(f"m{i}.py", "".join(f"def helper_{n}(x):\n    return x + {n}  # uses LIMIT_VALUE here, case {n}\n\n"
                                      for n in range(110)))
        answers = [self.EDIT.format(f"m{i}.py", "def helper_0(x):", "def helper_zero(x):") for i in range(1, 5)]
        calls = self.run_main(answers + ["DONE", "never"],
                              inputs=["zzz rename helper_0 where LIMIT_VALUE is used", "y", "y", "y", "y"])
        self.assertEqual(len(calls), 5)
        for i in range(1, 5):
            self.assertIn(f"--- m{i}.py (", calls[i - 1])  # the file to change next is still shown
            self.assertIn(b"def helper_zero(x):", read_bytes(f"m{i}.py"))
        self.assertTrue(any(prompt[1]["content"].startswith("--- m") and "--- m1.py" not in prompt[1]["content"]
                            for prompt in self.prompts))  # a prompt built afresh left out the first file changed

    def test_a_model_whose_files_were_cut_to_fit_is_told_to_answer_from_them(self):
        for i in range(1, 5):  # about 7,800 characters each: the four do not fit an 8,192-token window together
            write(f"m{i}.py", "".join(f"def helper_{n}(x):\n    return x + {n}  # uses LIMIT_VALUE here, case {n}\n\n"
                                      for n in range(110)))
        for marker in ("", "\nCONTINUE"):
            calls = self.run_main(["NEED: m1.py m2.py m3.py m4.py" + marker, "They add.", "never"])
            self.assertEqual(len(calls), 2, marker)
            self.assertRegex(self.sent[1], r"--- m4\.py \(lines 1-\d+ of 330\) ---")  # cut to its first lines
            self.assertTrue(self.sent[1].endswith("What happened after your last answer:\n" + tolken.FULL
                                                  + "\n\nzzz question"), marker)

    def test_markers_inside_an_edit_are_code(self):
        write("a.py", "for x in y:\n    pass\n")
        edit = self.EDIT.format("a.py", "    pass", "    continue\nDONE = 1")
        self.assertEqual(len(self.run_main([edit + "DONE", "never"], replies=["y"])), 1)  # no CONTINUE
        write("a.py", "for x in y:\n    pass\n")
        self.assertEqual(len(self.run_main([edit, "Planned.", "never"], replies=["y"])), 2)  # no DONE

    def test_declining_an_edit_ends_the_message(self):
        write("a.py", "old a\n")
        calls = self.run_main([self.EDIT.format("a.py", "old a", "new a") + "CONTINUE", "never"], replies=["n"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(read_bytes("a.py"), b"old a\n")

    def test_after_a_no_the_rest_of_the_answer_is_not_asked_about(self):
        for name in ("a.py", "b.py", "c.py", "d.py"):
            write(name, f"old {name}\n")
        three = "".join(self.EDIT.format(name, f"old {name}", f"new {name}") for name in ("a.py", "b.py", "c.py"))
        calls = self.run_main([three + "DELETE: d.py\nCONTINUE", "ok"], inputs=["zzz one", "y", "n", "zzz two"])
        self.assertEqual(len(calls), 2)  # the message ended at the no; the second call is the next message
        self.assertEqual([read_bytes(name) for name in ("a.py", "b.py", "c.py", "d.py")],
                         [b"new a.py\n", b"old b.py\n", b"old c.py\n", b"old d.py\n"])
        self.assertEqual(self.sent[1], "What happened after your last answer:\napplied a.py\n"
                                       "the user declined the edit to b.py; it was not applied\n"
                                       "your later changes were not made either: c.py, deleting d.py\n\nzzz two")

    def test_what_to_do_instead_goes_to_the_model_at_once(self):
        for name in ("a.py", "b.py", "c.py"):
            write(name, f"old {name}\n")
        three = "".join(self.EDIT.format(name, f"old {name}", f"new {name}") for name in ("a.py", "b.py", "c.py"))
        calls = self.run_main([three, "DONE", "never"], inputs=["zzz one", "y", "use a dict", "zzz two"])
        self.assertEqual(len(calls), 3)  # the answer to the comment, then the next message
        self.assertEqual(read_bytes("b.py"), b"old b.py\n")
        self.assertTrue(self.sent[1].endswith(
            "\n\napplied a.py\nthe user declined the edit to b.py; it was not applied. Instead, the user said: "
            "use a dict\nyour later changes were not made either: c.py\n" + tolken.GO_ON))
        self.assertIn("--- b.py (lines 1-1 of 1) ---\nold b.py", self.sent[1])  # the files it named, as they are now
        self.assertIn("--- c.py (lines 1-1 of 1) ---\nold c.py", self.sent[1])
        self.assertTrue(self.continues(2))
        self.assertEqual(self.sent[2], "zzz two")  # told once

    def test_the_next_message_tells_the_model_what_it_was_not_told(self):
        write("a.py", "old a\n")
        write("b.py", "old b\n")
        both = self.EDIT.format("a.py", "old a", "new a") + self.EDIT.format("b.py", "old b", "new b")
        self.run_main([both, "ok", "ok"], inputs=["zzz one", "y", "n", "zzz two", "zzz three"])
        self.assertEqual(self.sent[1], "What happened after your last answer:\napplied a.py\n"
                                       "the user declined the edit to b.py; it was not applied\n\nzzz two")
        self.assertEqual(self.sent[2], "zzz three")  # told once
        self.assertTrue(self.continues(2))

    def test_what_the_model_was_not_told_waits_for_a_call_that_reaches_it(self):
        write("a.py", "old a\n")
        edit = self.EDIT.format("a.py", "old a", "new a")
        self.run_main([edit, OSError("down"), "ok"], inputs=["zzz one", "n", "zzz two", "zzz three"])
        self.assertTrue(self.sent[1].startswith("What happened after your last answer:\nthe user declined"))
        self.assertTrue(self.sent[2].startswith("What happened after your last answer:\nthe user declined"))

    def test_a_message_whose_edits_all_landed_tells_nothing_more(self):
        write("a.py", "old a\n")
        self.run_main([self.EDIT.format("a.py", "old a", "new a") + "DONE", "ok"], inputs=["zzz one", "y", "zzz two"])
        self.assertEqual(self.sent[1], "zzz two")

    def test_a_failed_edit_is_retried_once(self):
        write("a.py", "old a\n")
        failing = self.EDIT.format("a.py", "missing", "x")
        calls = self.run_main([failing, failing, "never"])
        self.assertEqual(len(calls), 2)
        self.assertNotIn("old a", calls[0])
        self.assertIn("old a", calls[1])  # the retry shows the file, so its text can be copied exactly
        self.assertIn("could not apply an edit to a.py: its SEARCH text", self.sent[1])
        self.assertEqual(read_bytes("a.py"), b"old a\n")

    def test_a_created_file_is_shown_when_the_model_goes_on(self):
        create = "FILE: new.py\n<<<<<<< SEARCH\n=======\nfresh\n>>>>>>> REPLACE\nCONTINUE\n"
        calls = self.run_main([create, "done"], replies=["y"])
        self.assertEqual(len(calls), 2)
        self.assertIn("--- new.py (lines 1-1 of 1) ---\nfresh", calls[1])

    def test_going_on_without_changes_stops_after_one_more_call(self):
        self.assertEqual(len(self.run_main(["Plan first.\nCONTINUE", "Still planning.\nCONTINUE", "never"])), 2)

    def test_asking_again_for_shown_code_is_told_why_once_and_then_stops(self):
        write("a.py", "x\n")
        calls = self.run_main(["NEED: a.py"] * 3 + ["ok"], inputs=["zzz question", "zzz more"])
        self.assertEqual(len(calls), 4)  # the third answer ends the first message
        told = "What happened after your last answer:\n" + tolken.unmet("NEED: a.py", ["a.py"], [["a.py", 1, None]])[0]
        self.assertTrue(told.endswith("is as the file is now: a.py"), told)
        self.assertEqual(self.sent[2:], [told + "\n\nzzz question", told + "\n\nzzz more"])

    def test_asking_for_a_file_that_is_not_there_is_told(self):
        write("a.py", "x\n")
        calls = self.run_main(["NEED: `missing.py`, a.py", "NEED: missing.py", "There is none."])
        self.assertEqual(len(calls), 3)
        told = "What happened after your last answer:\nthere is no file to show for: missing.py\n\nzzz question"
        self.assertEqual(self.sent[1], "--- a.py (lines 1-1 of 1) ---\nx\n\n" + told)  # with the file that is there
        self.assertEqual(self.sent[2], told)

    READ = "<tool_call>\n<function={0}>\n<parameter=file>\n{1}\n</parameter>\n</function>\n</tool_call>"

    def test_a_tool_call_for_files_brings_them_and_stands_as_a_request(self):
        write("src/a.h", "body of a\n")
        write("src/b.h", "body of b\n")
        answer = "Let me look.\n\n" + self.READ.format("read", "src/a.h") + "\n" + self.READ.format("read", "src/b.h")
        calls = self.run_main([answer, "done"])
        self.assertEqual(len(calls), 2)
        self.assertIn("body of a", calls[1])
        self.assertIn("body of b", calls[1])
        self.assertTrue(self.sent[1].endswith("zzz question"), self.sent[1])  # asked again, with the files
        self.assertEqual(self.prompts[1][-2], {"role": "assistant",  # what the model sees of its answer
                                               "content": "Let me look.\n\nNEED: src/a.h\nNEED: src/b.h"})

    def test_a_tool_call_that_brings_nothing_is_told_there_are_no_tools_once_and_then_stops(self):
        write("a.py", "x\n")
        edit = "Now the edits.\n\n" + self.READ.format("edit", "a.py")  # as the model made them: without the change
        calls = self.run_main(["NEED: a.py", edit, edit, "ok"], inputs=["zzz question", "zzz more"])
        self.assertEqual(len(calls), 4)  # the third answer ends the first message
        told = ("What happened after your last answer:\n" + tolken.unmet("NEED: a.py", ["a.py"], [["a.py", 1, None]])[0]
                + "\n" + tolken.NO_TOOLS)
        self.assertEqual(self.sent[2:], [told + "\n\nzzz question", told + "\n\nzzz more"])
        self.assertFalse([message for message in self.prompts[3] if "<tool_call>" in message["content"]])

    def test_a_tool_call_that_names_nothing_is_told_there_are_no_tools(self):
        calls = self.run_main(["<tool_call>\n<function=pwd>\n</function>\n</tool_call>", "ok"])
        self.assertEqual(len(calls), 2)
        self.assertEqual(self.sent[1], "What happened after your last answer:\n" + tolken.NO_TOOLS + "\n\nzzz question")

    def test_a_full_window_still_brings_the_other_files_the_model_asks_for(self):
        write("big.py", "\n".join(f"line{i}" for i in range(1, 1001)) + "\n")
        write("b.py", "x\n")
        calls = self.run_main(["NEED: big.py", "NEED: b.py", "It is x.", "never"], n_ctx=3200)
        self.assertEqual(len(calls), 3)  # the third answer asks for nothing and changes nothing
        self.assertIn("--- big.py (lines 1-", calls[1])
        self.assertNotIn("line1000", calls[1])
        self.assertIn("--- b.py (lines 1-1 of 1) ---\nx", calls[2])

    def test_with_a_full_window_the_model_reads_on_and_then_makes_its_changes(self):
        for i in range(1, 5):  # about 7,800 characters each: the four do not fit an 8,192-token window together
            write(f"m{i}.py", "".join(f"def helper_{n}(x):\n    return x + {n}  # uses LIMIT_VALUE here, case {n}\n\n"
                                      for n in range(110)))
        told = "What happened after your last answer:\n{0}" + tolken.FULL + "\n\nzzz question"
        calls = self.run_main(["NEED: m1.py m2.py m3.py m4.py", "They add.\nNEED: m4.py:200-330 missing.py\nCONTINUE",
                               "FILE: new.py\n<<<<<<< SEARCH\n=======\nfresh\n>>>>>>> REPLACE\nDONE\n", "never"],
                              replies=["y"])
        self.assertEqual(len(calls), 3)  # no reply was needed to go on
        self.assertTrue(self.sent[1].endswith(told.format("")), self.sent[1][-600:])
        self.assertIn("--- m4.py (lines 200-330 of 330) ---", self.sent[2])
        self.assertTrue(self.sent[2].endswith(told.format("there is no file to show for: missing.py\n")),
                        self.sent[2][-600:])
        self.assertEqual(read_bytes("new.py"), b"fresh\n")

    def test_asking_again_for_a_file_cut_to_fit_the_window_ends_the_message(self):
        write("big.py", "\n".join(f"line{i}" for i in range(1, 1001)) + "\n")
        self.assertEqual(len(self.run_main(["NEED: big.py", "NEED: big.py", "never"], n_ctx=3200)), 2)

    def test_the_next_call_continues_the_conversation(self):
        write("a.py", "body of a\n")
        calls = self.run_main(["NEED: a.py", "It is a.", "Sure."], inputs=["zzz question", "zzz more"])
        self.assertEqual(len(calls), 3)
        self.assertTrue(self.continues(2) and self.continues(3))
        self.assertEqual(self.prompts[1][-2]["content"], "NEED: a.py")
        self.assertEqual(self.sent[1], "--- a.py (lines 1-1 of 1) ---\nbody of a\n\nzzz question")  # asked again
        self.assertEqual(self.sent[2], "zzz more")  # a.py is not sent twice

    def test_files_added_or_removed_between_messages_are_reported(self):
        write("old.py", "x\n")

        def change(number):
            if number == 1:
                write("new.py", "y\n")
                os.remove("old.py")

        self.run_main(["ok", "ok"], inputs=["zzz one", "zzz two"], during=change)
        self.assertIn("old.py", self.prompts[0][0]["content"])  # the file list
        self.assertTrue(self.continues(2))
        self.assertEqual(self.sent[1], "Files added since the file list above: new.py. "
                                       "Files removed since the file list above: old.py.\n\nzzz two")

    def test_a_file_the_model_creates_is_not_reported_again(self):
        create = "FILE: new.py\n<<<<<<< SEARCH\n=======\nfresh\n>>>>>>> REPLACE\n"
        self.run_main([create + "DONE\n", "ok"], inputs=["zzz one", "y", "zzz two"])
        self.assertEqual(self.sent[1], "zzz two")


class FakeModel:
    """Stands in for a model class: records what the session does with it."""

    def __init__(self, name, size=10_000, fail=False, answer=None):
        self.name, self.label, self.detail, self.size, self.url = name, f"fake · {name}", "1.0 GB", size, "fake://"
        self.fail, self.events, self.seen, self.answer = fail, [], [], answer or "from " + name

    def enter(self):
        if self.fail:
            raise OSError("no such model")
        self.events.append("enter")

    def leave(self):
        self.events.append("leave")

    def count(self, messages):
        return 10

    def chat(self, messages, ui=None, session=None):
        self.events.append("chat")
        self.seen.append(messages)
        return self.answer


class Interrupted:
    """A streamed answer that Ctrl+C ends after its first piece."""

    fp = None

    def __init__(self, text):
        self.line = b"data: " + json.dumps({"choices": [{"delta": {"content": text}}]}).encode()

    def __iter__(self):
        yield self.line
        raise KeyboardInterrupt

    def close(self):
        pass


class Models(InTempDir):
    def setUp(self):
        super().setUp()
        self.notes, self.ui = [], mock.Mock()
        self.ui.note = lambda text, kind="info": self.notes.append((kind, text))

    def test_ctrl_c_during_an_answer_ends_the_message_before_its_edits_and_commands(self):
        model = FakeModel("fake")
        answer = "FILE: made.txt\n<<<<<<< SEARCH\n=======\nhello\n>>>>>>> REPLACE\nRUN: python -m pytest --version\n"

        def chat(messages, ui=None, session=None):
            model.events.append("chat")
            return tolken.stream(Interrupted(answer), tolken.llama_line, ui, session)

        model.chat = chat
        session = tolken.Session(self.ui)
        session.model, session.approve = model, "auto"
        with mock.patch.object(tolken, "run_command") as ran:
            session.send("zzz make a file")
        self.assertEqual(model.events, ["chat"])
        self.assertFalse(os.path.exists("made.txt"))
        ran.assert_not_called()
        self.assertIn(("info", "cancelled"), self.notes)

    def test_esc_while_the_project_is_listed_or_searched_ends_the_message(self):
        write("a.py", "needle here\n")
        for stage in ("is_text", "read_text"):  # what listing and searching read a file with
            model, session = FakeModel("fake"), tolken.Session(self.ui)
            session.model = model

            def cancelling(*arguments, real=getattr(tolken, stage), session=session):
                session.cancel()
                return real(*arguments)

            with mock.patch.object(tolken, stage, cancelling):
                session.send("zzz where is the needle")
            self.assertEqual((model.events, session.ctx, session.listed), ([], [], set()), stage)
        self.assertEqual([text for _, text in self.notes], ["cancelled", "cancelled"])

    def test_the_user_is_told_once_that_untracked_files_are_no_longer_listed(self):
        session = tolken.Session(self.ui)
        session.model = FakeModel("fake")
        with mock.patch.object(tolken, "UNTRACKED", False):
            session.send("zzz one")
            session.send("zzz two")
        self.assertEqual(len([text for kind, text in self.notes if kind == "warn" and "only the files" in text]), 1)

    def test_how_a_message_ended_suggests_the_next_one(self):
        edit = "FILE: a.py\n<<<<<<< SEARCH\n{}\n=======\n{}\n>>>>>>> REPLACE\n"
        ui = mock.Mock()
        ui.confirm.return_value = True

        def after(*answers, run=("python -m pytest",), cancel=False):
            """The session after one message that the model answered with these, call by call."""
            write("a.py", "old\n")
            session, left = tolken.Session(ui, 8192), list(answers)

            def chat(*_):
                if cancel:
                    session.cancel()
                return left.pop(0)

            with mock.patch.object(tolken, "chat", chat), mock.patch.object(tolken, "count", lambda *_: 10), \
                    mock.patch.object(tolken, "RUN", list(run)):
                session.send("zzz change a.py")
                self.assertEqual(left, [])
                return session

        self.assertEqual(after("It prints old.").suggestion, "")
        self.assertEqual(after("Plan first.\nCONTINUE", "Still planning.\nCONTINUE").suggestion, "continue")
        self.assertEqual(after(*[edit.format("no such line", "x")] * 2).suggestion, "try again")
        self.assertEqual(after("NEED: missing.py", "NEED: missing.py").suggestion, "try again")
        self.assertEqual(after(edit.format("old", "new") + "DONE").suggestion, "")  # git commit is not allowed
        session = after(edit.format("old", "new") + "DONE", run=["git commit", "git add"])
        self.assertEqual(session.suggestion, "commit the changes")
        session.undo()
        self.assertEqual(session.suggestion, "")
        self.assertEqual(after("Plan first.\nCONTINUE", cancel=True).suggestion, "")

    def test_the_model_is_asked_for_the_next_message_outside_the_conversation(self):
        session, seen, reply = tolken.Session(self.ui), [], ['"Add a test for parse_duration."\nIt has none yet.\n']
        model = session.model = FakeModel("fake")

        def chat(messages, ui=None, call=None, think=None):
            seen.append((messages, think))
            return reply[0]

        model.chat = chat
        self.assertEqual((session.suggest(), seen), ("", []))  # no conversation to go on from: nothing is asked
        log = [{"role": "system", "content": "rules"}, {"role": "user", "content": "q"},
               {"role": "assistant", "content": "a"}]
        session.log, session.history = list(log), [("q", "a")]
        self.assertEqual(session.suggest(), "Add a test for parse_duration.")
        messages, think = seen[0]
        self.assertEqual((messages[:3], messages[3]["role"], think), (log, "user", False))
        self.assertIn("most likely to send next", messages[3]["content"])
        self.assertEqual((session.log, session.history), (log, [("q", "a")]))  # the conversation is as it was
        for unfit in ("", "FILE: a.py\n<<<<<<< SEARCH\n", "NEED: a.py", "DONE", "x" * 81):
            reply[0] = unfit
            self.assertEqual(session.suggest(), "", unfit)
        model.chat = mock.Mock(side_effect=OSError("the server is down"))
        self.assertEqual(session.suggest(), "")
        model.chat, model.count = chat, lambda messages: 10 ** 9  # no room for the question
        seen.clear()
        self.assertEqual((session.suggest(), seen), ("", []))

    def test_the_call_for_a_suggestion_ends_after_its_first_line(self):
        read = []

        class Lines:
            """A streamed answer that would go on for a thousand lines."""

            fp = None

            def __iter__(self):
                for number in range(1000):
                    read.append(number)
                    yield b"data: " + json.dumps({"choices": [{"delta": {"content": f"line {number}\n"}}]}).encode()

            def close(self):
                pass

        session = tolken.Session(self.ui)
        session.model = FakeModel("fake")
        session.model.chat = lambda messages, ui=None, call=None, think=None: tolken.stream(
            Lines(), tolken.llama_line, ui, call)
        session.log = [{"role": "system", "content": "rules"}, {"role": "user", "content": "q"}]
        self.assertEqual(session.suggest(), "line 0")
        self.assertLess(len(read), 5)

    def test_a_call_cancelled_before_its_answer_is_not_reported_as_a_server_error(self):
        model, session = FakeModel("fake"), tolken.Session(self.ui)

        def chat(messages, ui=None, called=None):
            session.cancel()
            raise OSError("the connection was closed")

        model.chat = chat
        session.model = model
        session.send("zzz hello")
        self.assertEqual([text for _, text in self.notes if "cannot reach" in text or text == "cancelled"],
                         ["cancelled"])

    def test_a_loaded_file_that_cannot_be_read_is_not_reported_as_a_server_error(self):
        write("a.py", "x\n")
        session = tolken.Session(self.ui)
        session.model = FakeModel("fake")
        with mock.patch.object(tolken, "read_text", side_effect=PermissionError(13, "Permission denied", "a.py")):
            session.send("zzz look at @a.py")
        self.assertIn(("bad", "could not read a.py: Permission denied"), self.notes)
        self.assertEqual([text for _, text in self.notes if "cannot reach" in text], [])

    def test_use_switches_the_model_and_keeps_the_conversation(self):
        session = tolken.Session(self.ui, 8192, "demo.gguf")
        self.assertEqual((session.size, session.model.label), (8192, "llama.cpp · demo"))
        session.ctx, session.history = [["a.py", 1, None]], [("q", "a")]
        one, two, broken = FakeModel("one", 10_000), FakeModel("two", 20_000), FakeModel("broken", fail=True)
        self.assertTrue(session.use(one))
        self.assertEqual((session.size, one.events), (10_000, ["enter"]))
        self.assertTrue(session.use(two))
        self.assertEqual((session.size, one.events, two.events), (20_000, ["enter", "leave"], ["enter"]))
        self.assertFalse(session.use(broken))
        self.assertIs(session.model, two)
        self.assertEqual(self.notes, [("info", "model: fake · one · 10,000 tokens"),
                                      ("info", "model: fake · two · 20,000 tokens"),
                                      ("bad", "could not load fake · broken: no such model")])
        self.assertEqual((session.ctx, session.history), ([["a.py", 1, None]], [("q", "a")]))
        session.clear()
        session.send("zzz hello")  # counted and answered by the model in use
        self.assertEqual((session.history, two.events[-1]), ([("zzz hello", "from two")], "chat"))

    def test_a_new_model_or_clear_builds_the_prompt_afresh(self):
        session, one, two = tolken.Session(self.ui), FakeModel("one"), FakeModel("two")
        session.use(one)
        session.send("zzz a")
        session.send("zzz b")
        self.assertEqual(len(one.seen[1]), 4)  # the first call's prompt, its answer and the new message
        session.use(one)  # the same model again: its cache still holds the conversation
        session.send("zzz c")
        self.assertEqual(len(one.seen[2]), 6)
        session.use(two)
        session.send("zzz d")
        # Built afresh: the code with the first kept message, then the exchanges, then the new message.
        self.assertEqual(two.seen[0][1]["content"], tolken.NO_CODE + "\n\nzzz a")
        self.assertEqual([m["content"] for m in two.seen[0][2:]],
                         ["from one", "zzz b", "from one", "zzz c", "from one", "zzz d"])
        session.clear()
        session.send("zzz e")
        self.assertEqual(len(two.seen[1]), 2)

    def test_an_answer_cut_off_while_thinking_is_asked_again_without_thinking(self):
        asked = []

        class Thinker(FakeModel):
            def chat(self, messages, ui=None, session=None, think=None):
                asked.append((think, len(messages)))
                session.thought = session.cut = think is None  # it thinks until the answer's room runs out
                return "" if think is None else "the answer"

        session = tolken.Session(self.ui)
        session.use(Thinker("one", 65536))
        session.send("zzz")
        self.assertEqual(asked, [(None, 2), (False, 2)])  # the same prompt, without thinking
        self.assertEqual(session.history, [("zzz", "the answer")])
        self.assertEqual(session.log[-1]["content"], "the answer")
        self.assertIn(("warn", "the answer reached max_out (2,000 tokens) while the model was thinking; "
                               "asking again without thinking"), self.notes)

    def test_an_answer_cut_off_without_thinking_is_kept_with_a_warning_and_continued(self):
        asked, sent = [], []

        class Talker(FakeModel):
            def chat(self, messages, ui=None, session=None, think=None):
                asked.append(think)
                sent.append(messages[-1]["content"])
                session.cut = len(asked) == 1
                return "a long answer" if len(asked) == 1 else "the rest"

        session = tolken.Session(self.ui)
        session.use(Talker("one", 65536))
        session.send("zzz")
        self.assertEqual((asked, session.history), ([None, None], [("zzz", "the rest")]))
        self.assertIn(("warn", "the answer reached max_out (2,000 tokens) and was cut off"), self.notes)
        self.assertTrue(sent[1].startswith("your answer was cut off at the length limit (2,000 tokens);"))

    def test_a_model_that_keeps_editing_stops_after_max_calls(self):
        write("a.txt", "x\n")
        flip = ["FILE: a.txt\n<<<<<<< SEARCH\nx\n=======\ny\n>>>>>>> REPLACE\n",
                "FILE: a.txt\n<<<<<<< SEARCH\ny\n=======\nx\n>>>>>>> REPLACE\n"]
        answers, model = flip * 5, FakeModel("one")
        model.chat = lambda *_, **__: answers.pop(0)
        session = tolken.Session(self.ui)
        session.use(model)
        session.approve = "auto"
        with mock.patch.object(tolken, "MAX_CALLS", 3):
            session.send("zzz change it")
        self.assertEqual(len(answers), 10 - 3)
        self.assertIn(("info", "stopped after 3 calls; reply to let the model go on"), self.notes)

    def test_thinking_past_think_max_ends_the_stream(self):
        class Response:
            fp, closed = None, False

            def __iter__(self):
                chunk = lambda delta: f"data: {json.dumps({'choices': [{'delta': delta}]})}\n".encode()
                return iter([chunk({"reasoning_content": f"t{i} "}) for i in range(5)]
                            + [chunk({"content": "answer"}), b"data: [DONE]\n"])

            def close(self):
                self.closed = True

        for cap, thoughts, answer in ((3, 3, ""), (None, 5, "answer")):
            session, response = tolken.Session(self.ui), Response()
            with mock.patch.object(tolken, "THINK_MAX", cap):
                self.assertEqual(tolken.stream(response, tolken.llama_line, self.ui, session), answer)
            self.assertEqual((self.ui.thinking.call_count, session.overthought, response.closed),
                             (thoughts, cap is not None, True))
            self.ui.thinking.reset_mock()

    def test_thinking_past_think_max_is_asked_again_without_thinking(self):
        asked = []

        class Thinker(FakeModel):
            def chat(self, messages, ui=None, session=None, think=None):
                asked.append(think)
                session.thought = session.overthought = think is None or self.name == "stubborn"
                return "" if session.overthought else "the answer"

        for name, history in (("one", [("zzz", "the answer")]), ("stubborn", [])):
            session, asked[:] = tolken.Session(self.ui), []
            session.use(Thinker(name, 65536))
            with mock.patch.object(tolken, "THINK_MAX", 3000):
                session.send("zzz")
            self.assertEqual((asked, session.history), ([None, False], history))
        self.assertIn(("warn", "the model thought for 3,000 tokens (think_max); asking again without thinking"),
                      self.notes)
        self.assertEqual(self.notes[-1], ("bad", "the model thought for 3,000 tokens again and gave no answer; "
                                                 "raise think_max in settings.json"))

    def test_an_unreadable_stream_ends_the_message_with_a_note(self):
        class Garbled(FakeModel):
            def chat(self, messages, ui=None, session=None, think=None):
                raise json.JSONDecodeError("Expecting value", "data: {oops", 6)

        session = tolken.Session(self.ui)
        session.use(Garbled("one"))
        session.send("zzz")
        self.assertEqual(session.log, [])
        self.assertIn(("bad", "the server sent an answer that could not be read: Expecting value: line 1 column 7 "
                              "(char 6)"), self.notes)

    def test_a_conversation_that_no_longer_fits_is_built_afresh(self):
        model = FakeModel("one")
        session = tolken.Session(self.ui)
        session.use(model)
        session.send("zzz a")
        session.log[-1]["content"] += "x" * 100_000  # as if the conversation had grown past the window
        with mock.patch.object(model, "count", lambda messages: sum(len(m["content"]) for m in messages) // 4):
            session.send("zzz b")
        self.assertEqual([m["content"] for m in model.seen[1][2:]], ["from one", "zzz b"])
        self.assertEqual(model.seen[1][1]["content"], tolken.NO_CODE + "\n\nzzz a")
        self.assertTrue(any(text.startswith("rebuilt: no code | ") for _, text in self.notes))

    def test_a_larger_window_keeps_more_of_the_conversation(self):
        for size, exchanges in ((8192, 1), (65536, 3)):
            model = FakeModel("one", size, answer="x" * 2000)
            session = tolken.Session(self.ui)
            session.use(model)
            for question in ("zzz one", "zzz two", "zzz three", "zzz four"):
                session.log = []  # as if the conversation no longer fitted, so the prompt is built afresh
                session.send(question)
            self.assertEqual(len(model.seen[-1]), 2 + 2 * exchanges, size)  # system, the exchanges, the question

    def test_pick_by_number_name_or_unique_part(self):
        found = [tolken.Llama(8192, "Bonsai-27B.gguf"), tolken.Ollama("bonsai-2:27b"), tolken.Ollama("qwen3:8b")]
        self.assertIs(tolken.pick(found, "2"), found[1])
        self.assertIs(tolken.pick(found, "QWEN"), found[2])
        self.assertIs(tolken.pick(found, "bonsai-2:27b"), found[1])  # a full name wins over partial matches
        self.assertIs(tolken.pick(found, "llama.cpp"), found[0])
        for wanted in ("bonsai", "llama", "0", "9", "nothing"):  # "llama" is also part of "ollama"
            self.assertIsNone(tolken.pick(found, wanted), wanted)

    def test_found_code_is_capped_whatever_the_window(self):
        budgets = []
        with mock.patch.object(tolken, "search", lambda question, budget, *_: budgets.append(budget) or []), \
                mock.patch.object(tolken, "count", lambda *_: 10), \
                mock.patch.object(tolken, "chat", lambda *_: "ok"):
            for size in (4000, 8192, 32768):
                tolken.Session(self.ui, size).send("zzz")
        self.assertLess(budgets[0], tolken.SEARCH_TOKENS * 3)  # a small window is the limit itself
        self.assertEqual(budgets[1:], [tolken.SEARCH_TOKENS * 3] * 2)

    def test_plain_prompt_lists_and_switches_models(self):
        two, out = FakeModel("two"), Out()
        info = {"default_generation_settings": {"n_ctx": 8192}, "model_path": "demo.gguf"}
        with mock.patch.object(tolken, "models", lambda: [tolken.Llama(8192, "demo.gguf"), two]), \
                mock.patch.object(tolken, "props", lambda url: info), \
                mock.patch("builtins.input", side_effect=["/model", "/model nope", "/model 2", "zzz hi", EOFError]), \
                mock.patch.object(tolken.sys, "stdout", out):
            tolken.main()
        printed = out.getvalue()
        self.assertIn("1. llama.cpp · demo · 8,192 tokens  (current)\n2. fake · two · 1.0 GB\n", printed)
        self.assertIn("[no single model matches 'nope']", printed)
        self.assertIn("[model: fake · two · 10,000 tokens]", printed)
        self.assertEqual(two.events, ["enter", "chat"])

    def test_plain_prompt_starts_on_the_model_the_settings_name(self):
        two, out = FakeModel("two"), Out()
        with mock.patch.object(tolken, "MODEL", "two"), mock.patch.object(tolken, "models", lambda: [two]), \
                mock.patch.object(tolken, "props", lambda url: self.fail("llama-server was asked")), \
                mock.patch("builtins.input", side_effect=EOFError), \
                mock.patch.object(tolken.sys, "stdout", out):
            tolken.main()
        self.assertIn("[model: fake · two · 10,000 tokens]\nfake:// | 10000 tokens", out.getvalue())

    def test_without_a_model_in_the_settings_the_first_listed_is_started(self):
        two, out = FakeModel("two"), Out()
        with mock.patch.object(tolken, "models", lambda: [two, FakeModel("three")]), \
                mock.patch("builtins.input", side_effect=EOFError), \
                mock.patch.object(tolken.sys, "stdout", out):
            tolken.main()
        self.assertIn("[model: fake · two · 10,000 tokens]", out.getvalue())
        self.assertEqual(two.events, ["enter"])

    def test_startup_names_the_model_to_start_with(self):
        found = [FakeModel("two")]
        with mock.patch.object(tolken, "models", lambda: found):
            self.assertEqual(tolken.startup(), "two")
            with mock.patch.object(tolken, "MODEL", "three"):
                self.assertEqual(tolken.startup(), "three")
            found.clear()
            self.assertEqual(tolken.startup(), "")
        self.assertIn("[no model server answers]", self.printed.getvalue())


class Logs(InTempDir):
    """The files the sessions are kept in and /resume reads, with the model replaced by canned answers."""

    EDIT, run_main, continues = Rounds.EDIT, Rounds.run_main, Rounds.continues

    def setUp(self):
        super().setUp()
        folder = tempfile.TemporaryDirectory()  # not in the project folder, whose files are listed in the prompt
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        patch = mock.patch.object(tolken, "SESSIONS", self.folder)
        patch.start()
        self.addCleanup(patch.stop)

    def lines(self):
        """The lines of the one session file."""
        (name,) = os.listdir(self.folder)
        with open(os.path.join(self.folder, name), encoding="utf-8", newline="") as f:
            return [json.loads(line) for line in f]

    def session(self, name):
        """A session whose model is a FakeModel of this name."""
        session = tolken.Session(mock.Mock())
        session.model = FakeModel(name)
        return session

    def kept(self, name, project, *messages, written=None):
        """Write a session file as tolken keeps it: a call's line, then a line for each of messages. Returns its path."""
        lines = [{"time": "2020-01-01T00:00:00", "project": project, "call": 1}]
        lines += [{"message": message, "answer": "an answer", "ctx": [], "pins": [], "untold": []} for message in messages]
        path = os.path.join(self.folder, name)
        write(path, "".join(json.dumps(line) + "\n" for line in lines))
        if written:
            os.utime(path, (written, written))
        return path

    def test_each_call_is_logged_with_what_it_added_to_the_prompt_and_its_raw_answer(self):
        write("a.py", "old a\n")
        answer = self.EDIT.format("a.py", "old a", "new a") + "CONTINUE"
        self.run_main([answer, "done\r\n"], replies=["y"])
        first, report, second, message = self.lines()
        self.assertEqual(first, {"time": first["time"], "project": os.getcwd(), "model": "llama.cpp · demo", "call": 1,
                                 "whole": True, "messages": self.prompts[0], "thinking": "", "answer": answer,
                                 "cut": False})
        time.strptime(first["time"], "%Y-%m-%dT%H:%M:%S")
        self.assertEqual(report, {"report": ["applied a.py"]})
        self.assertTrue(self.continues(2))  # so only the message it added is logged
        self.assertEqual((second["call"], second["whole"], second["messages"], second["answer"]),
                         (2, False, self.prompts[1][-1:], "done\r\n"))
        self.assertEqual(message, {"message": "zzz question", "answer": "done\r\n", "ctx": [["a.py", 1, None]],
                                   "pins": [["a.py", 1, None]], "untold": []})  # what /resume reads

    def test_a_message_ends_with_its_line_only_if_it_got_an_answer(self):
        write("a.py", "old a\n")
        self.run_main([OSError("down")])
        self.assertEqual(os.listdir(self.folder), [])
        answer = self.EDIT.format("a.py", "old a", "new a") + "CONTINUE"
        self.run_main([answer, OSError("down")], replies=["y"])  # the server fails after the first answer
        self.assertEqual([(line.get("message"), line.get("answer")) for line in self.lines()[2:]],
                         [("zzz question", answer)])

    def test_resume_brings_back_the_messages_and_the_loaded_code_and_goes_on_in_the_same_file(self):
        write("a.py", "needle = 1\n")
        first = self.session("one")
        first.send("zzz look at @a.py")
        first.send("zzz and again")
        (name,) = os.listdir(self.folder)
        second = self.session("two")
        second.send("zzz something else")  # forgotten when the other session is taken up
        second.resume(os.path.join(self.folder, name))
        self.assertEqual(first.history, [("zzz look at @a.py", "from one"), ("zzz and again", "from one")])
        self.assertEqual((second.history, second.ctx, second.pins, second.untold, second.log),
                         (first.history, [["a.py", 1, None]], [["a.py", 1, None]], [], []))
        second.send("zzz go on")
        prompt = "\n".join(message["content"] for message in second.model.seen[-1])  # built afresh
        for part in ("needle = 1", "zzz look at @a.py", "zzz and again", "from one", "zzz go on"):
            self.assertIn(part, prompt)
        self.assertNotIn("zzz something else", prompt)
        with open(os.path.join(self.folder, name), encoding="utf-8") as f:
            lines = [json.loads(line) for line in f]
        self.assertEqual([line["message"] for line in lines if "message" in line],
                         ["zzz look at @a.py", "zzz and again", "zzz go on"])
        self.assertEqual(len(os.listdir(self.folder)), 2)  # its own and the one it took up: none was begun

    def test_resume_leaves_the_session_as_it_is_when_the_file_cannot_be_read(self):
        session = self.session("one")
        session.send("zzz hello")
        with self.assertRaises(OSError):
            session.resume(os.path.join(self.folder, "missing.jsonl"))
        self.assertEqual(session.history, [("zzz hello", "from one")])

    def test_sessions_are_listed_for_this_folder_with_the_last_written_to_first(self):
        here = os.getcwd()
        old = self.kept("b.jsonl", here, "zzz first   question\nof two lines", "zzz second", written=1_000_000_000)
        new = self.kept("a.jsonl", here, "x" * 70, written=1_000_000_060)
        self.kept("c.jsonl", os.path.dirname(here), "asked in another folder")
        self.kept("d.jsonl", here)  # none of its messages got an answer
        with open(self.kept("e.jsonl", here, "whole"), "a", encoding="utf-8") as f:
            f.write('{"message": "cut off as it was writ')
        write(os.path.join(self.folder, "notes.txt"), "not a session")
        own = self.kept("f.jsonl", here, "the running one")
        when = [time.strftime("%Y-%m-%d %H:%M", time.localtime(written)) for written in (1_000_000_060, 1_000_000_000)]
        self.assertEqual(tolken.sessions(own), [(new, f"{when[0]} · 1 message · {'x' * 59}…"),
                                                (old, f"{when[1]} · 2 messages · zzz first question of two lines")])
        with mock.patch.object(tolken, "SESSIONS", None):
            self.assertEqual(tolken.sessions(), [])
        with mock.patch.object(tolken, "SESSIONS", os.path.join(self.folder, "none")):
            self.assertEqual(tolken.sessions(), [])

    def test_clear_begins_a_new_file(self):
        session = self.session("one")
        session.send("zzz one")
        session.send("zzz two")
        session.clear()
        session.send("zzz three")
        self.assertEqual(sorted(text.split(" · ", 1)[1] for _, text in tolken.sessions()),
                         ["1 message · zzz three", "2 messages · zzz one"])

    def test_the_plain_prompt_lists_the_sessions_and_takes_one_up(self):
        session = self.session("one")
        tolken.choose_session(session, "")
        session.send("zzz first")
        tolken.choose_session(session, "")  # the running session is not offered
        self.assertEqual(self.printed.getvalue(), "[no earlier session in this folder]\n" * 2)
        session.clear()
        for wanted in ("", "7", "x", "1"):
            tolken.choose_session(session, wanted)
        self.assertRegex(self.printed.getvalue(), r"\n1\. [\d-]+ [\d:]+ · 1 message · zzz first\n"
                         r"\[/resume NUMBER takes one up\]\n\[no session is numbered '7'\]\n"
                         r"\[no session is numbered 'x'\]\n> zzz first\nfrom one\n\[resumed · 1 message\]\n$")
        self.assertEqual(session.history, [("zzz first", "from one")])

    def test_resume_is_a_command_of_the_plain_prompt(self):
        calls = self.run_main(["the first answer", "the second answer"],
                              inputs=["zzz first", "/clear", "/resume 1", "zzz second"])
        self.assertIn("zzz first\n\nthe first answer", calls[1])

    def test_think_is_a_command_of_the_plain_prompt(self):
        with mock.patch.object(tolken, "THINK", False):
            self.assertEqual(len(self.run_main(["an answer"], inputs=["/think high", "zzz question"])), 1)
            self.assertEqual(tolken.THINK, "high")

    def test_an_edit_that_failed_is_logged_as_the_model_is_told_of_it(self):
        self.run_main(["FILE: a.py\n<<<<<<< SEARCH\nold\n>>>>>>> REPLACE\n", "DONE"])
        self.assertEqual(self.lines()[1], {"report": [
            "1 edit block(s) could not be read and were ignored: 1 with no ======= line between the old and the "
            f"new lines. Write each change like this:\n{tolken.FORM}"]})

    def test_images_are_logged_as_their_number(self):
        write_bytes("shot.png", png_bytes())
        model, session = FakeModel("eye"), tolken.Session(mock.Mock())
        model.vision = True
        session.use(model)
        session.send("zzz what is in @shot.png")
        line, _ = self.lines()
        self.assertEqual([message.get("images") for message in line["messages"]], [None, 1])
        self.assertEqual(len(model.seen[0][1]["images"]), 1)  # the model was sent the image itself

    def test_the_newest_30_logs_are_kept(self):
        for number in range(35):
            write(os.path.join(self.folder, f"20200101-0000{number:02}-1.jsonl"), "")
        write(os.path.join(self.folder, "notes.txt"), "")
        self.run_main(["ok"])
        names = sorted(os.listdir(self.folder))
        self.assertEqual((len(names), names[0]), (31, "20200101-000006-1.jsonl"))  # 29 old ones, the new one, the notes

    def test_a_session_taken_up_again_is_not_deleted_for_its_old_name(self):
        for number in range(31):
            written = 2_000_000_000 if number == 0 else 1_000_000_000 + number  # the oldest by name was used last
            self.kept(f"20200101-0000{number:02}-1.jsonl", os.getcwd(), "zzz", written=written)
        self.run_main(["ok"])
        self.assertEqual(sorted(os.listdir(self.folder))[:2], ["20200101-000000-1.jsonl", "20200101-000003-1.jsonl"])

    def test_nothing_is_logged_without_a_folder(self):
        with mock.patch.object(tolken, "SESSIONS", None):
            self.run_main(["ok"])
        self.assertEqual(os.listdir(self.folder), [])

    def test_a_log_that_cannot_be_written_is_given_up_with_one_warning(self):
        write("taken", "")  # a file where the folder should be
        session = tolken.Session(mock.Mock())
        with mock.patch.object(tolken, "SESSIONS", os.path.abspath("taken")):
            session.keep(answer="one")
            session.keep(answer="two")
        self.assertEqual([call.args[1] for call in session.ui.note.call_args_list], ["warn"])


class Settings(InTempDir):
    def setUp(self):
        super().setUp()
        for name in ("SERVERS", "MODEL", "CONTEXT", "THINK", "THINK_MAX", "MAX_OUT", "OPTIONS", "APPROVE", "RUN",
                     "INSTRUCTIONS", "SUGGEST", "RULES"):
            patch = mock.patch.object(tolken, name, getattr(tolken, name))  # put back what load_settings changes
            patch.start()
            self.addCleanup(patch.stop)

    def test_a_missing_file_is_written_with_the_defaults(self):
        tolken.load_settings("settings.json")
        with open("settings.json", encoding="utf-8") as f:
            self.assertEqual(json.load(f), {"servers": ["http://localhost:11434", "http://localhost:8080"],
                                            "model": "", "context": None, "think": False, "think_max": None,
                                            "max_out": 2000,
                                            "options": {"temperature": 0.2}, "approve": "ask",
                                            "run": ["python -m pytest", "python -m unittest"],
                                            "instructions": "", "suggest": "rules"})
        self.assertIn("[wrote the default settings to settings.json]", self.printed.getvalue())

    def test_without_instructions_the_rules_end_with_the_running_part(self):
        for settings in ({}, {"instructions": ""}, {"instructions": "  \n"}):
            write("settings.json", json.dumps(settings))
            tolken.load_settings("settings.json")
            self.assertEqual(tolken.RULES, tolken.WRITING + "\n\n" + tolken.running(tolken.RUN))

    def test_the_file_replaces_the_defaults(self):
        write("settings.json", json.dumps({"servers": "http://192.168.1.50:11434/", "think": "high",
                                           "think_max": 4000, "context": 16384, "options": {"top_k": 20},
                                           "tempreature": 1, "approve": "auto", "run": ["ctest --test-dir build"],
                                           "instructions": "Run RUN: build.cmd before DONE.\n"}))
        tolken.load_settings("settings.json")
        self.assertEqual((tolken.SERVERS, tolken.MODEL, tolken.THINK, tolken.CONTEXT, tolken.MAX_OUT,
                          tolken.OPTIONS, tolken.APPROVE, tolken.RUN),
                         (["http://192.168.1.50:11434"], "", "high", 16384, 2000, {"top_k": 20}, "auto",
                          ["ctest --test-dir build"]))
        self.assertEqual((tolken.THINK_MAX, tolken.Session().think_max), (4000, 4000))
        self.assertEqual(tolken.Session().approve, "auto")
        self.assertIn("These commands are allowed (arguments may follow them): ctest --test-dir build.", tolken.RULES)
        self.assertTrue(tolken.RULES.endswith("redirection.\n\nRun RUN: build.cmd before DONE."))
        self.assertIn("unknown settings ignored: tempreature", self.printed.getvalue())

    def test_a_setting_of_the_wrong_kind_exits_naming_it(self):
        for settings, name in (({"run": "python -m pytest"}, "run"), ({"max_out": "2000"}, "max_out"),
                               ({"servers": [8080]}, "servers"), ({"think": 1}, "think"), ({"context": "8k"}, "context"),
                               ({"suggest": True}, "suggest")):
            write("settings.json", json.dumps(settings))
            with self.assertRaises(SystemExit) as caught:
                tolken.load_settings("settings.json")
            self.assertTrue(caught.exception.code.startswith(f'settings.json: "{name}" must be '), name)

    def test_one_setting_is_saved_into_the_file_and_applied(self):
        write("settings.json", json.dumps({"think": "high", "tempreature": 1}))
        with mock.patch.object(tolken, "SETTINGS", "settings.json"):
            tolken.save_setting("max_out", 8000)
            tolken.save_setting("run", ["build.cmd"])
        with open("settings.json", encoding="utf-8") as f:  # what else the file holds is kept
            self.assertEqual(json.load(f), {"think": "high", "tempreature": 1, "max_out": 8000, "run": ["build.cmd"]})
        self.assertEqual((tolken.MAX_OUT, tolken.RUN), (8000, ["build.cmd"]))
        self.assertEqual(tolken.current_settings()["max_out"], 8000)
        self.assertIn("These commands are allowed (arguments may follow them): build.cmd.", tolken.RULES)

    def test_a_setting_is_saved_with_its_own_letters(self):
        with mock.patch.object(tolken, "SETTINGS", "settings.json"):
            tolken.save_setting("instructions", "Türkçe yanıt ver; çıktıyı kısa tut.")
            self.assertIn("Türkçe yanıt ver; çıktıyı kısa tut.".encode("utf-8"), read_bytes("settings.json"))
            tolken.load_settings("settings.json")  # and read back as it was
        self.assertEqual(tolken.INSTRUCTIONS, "Türkçe yanıt ver; çıktıyı kısa tut.")

    def test_a_value_of_the_wrong_kind_or_a_broken_file_is_not_saved(self):
        write("settings.json", '{"max_out": 4000}')
        with mock.patch.object(tolken, "SETTINGS", "settings.json"):
            with self.assertRaises(ValueError) as caught:
                tolken.save_setting("max_out", "lots")
            self.assertEqual(str(caught.exception), '"max_out" must be a whole number')
            self.assertEqual((read_bytes("settings.json"), tolken.MAX_OUT), (b'{"max_out": 4000}', 2000))
            write("settings.json", '{"max_out": 4000,}')
            with self.assertRaises(ValueError):
                tolken.save_setting("max_out", 8000)
            self.assertEqual((read_bytes("settings.json"), tolken.MAX_OUT), (b'{"max_out": 4000,}', 2000))
            os.remove("settings.json")
            tolken.save_setting("max_out", 8000)  # a file that is gone is written anew
            self.assertEqual(json.loads(read_bytes("settings.json")), {"max_out": 8000})

    def test_think_is_set_for_the_run_and_not_saved(self):
        with mock.patch.object(tolken, "SETTINGS", "settings.json"), mock.patch.object(tolken, "THINK", False):
            self.assertEqual(tolken.set_think(""), "thinking: off")
            for wanted, value in (("high", "high"), ("on", True), ("off", False), ("low", "low")):
                self.assertEqual(tolken.set_think(wanted), f"thinking: {wanted}")
                self.assertEqual(tolken.THINK, value)
            self.assertEqual(tolken.set_think("lots"), "/think takes one of: off, on, low, medium, high")
            self.assertEqual((tolken.set_think(""), tolken.THINK), ("thinking: low", "low"))
            tolken.save_setting("max_out", 2000)  # another setting saved leaves it in use, and out of the file
            self.assertEqual((tolken.THINK, json.loads(read_bytes("settings.json"))), ("low", {"max_out": 2000}))

    def test_a_session_takes_up_a_changed_setting(self):
        with mock.patch.object(tolken, "SETTINGS", "settings.json"):
            session = tolken.Session(mock.Mock())
            session.log = [{"role": "system", "content": "the rules as they were"}]
            session.configure("think", "low")
            self.assertEqual((tolken.THINK, len(session.log)), ("low", 1))  # the conversation goes on as it was
            session.configure("approve", "auto")
            self.assertEqual(session.approve, "auto")
            session.configure("instructions", "Answer in Turkish.")
            self.assertEqual(session.log, [])  # the system prompt changed: the next prompt is built afresh
            self.assertTrue(tolken.RULES.endswith("Answer in Turkish."))

    def test_a_broken_file_exits_with_the_error(self):
        write("settings.json", '{"think": true,}')
        with self.assertRaises(SystemExit) as caught:
            tolken.load_settings("settings.json")
        self.assertRegex(caught.exception.code, r"^settings\.json: .*line 1 column \d+")
        write("settings.json", '["http://localhost:11434"]')
        with self.assertRaises(SystemExit):
            tolken.load_settings("settings.json")


class Terminal(InTempDir):
    def test_y_or_yes_says_yes_and_any_other_text_is_what_to_do_instead(self):
        for typed, answer in (("y", True), ("Y", True), ("yes", True), (" YES ", True), ("n", False), ("no", False),
                              ("", False), ("use a dict", "use a dict")):
            with mock.patch("builtins.input", return_value=typed):
                self.assertEqual(tolken.Plain().answer("? "), answer, typed)

    def test_single_and_multi_line_message(self):
        with mock.patch("builtins.input", return_value="  hi  "):
            self.assertEqual(tolken.read_message(), "hi")
        with mock.patch("builtins.input", side_effect=['"""', "a", " b", '"""']):
            self.assertEqual(tolken.read_message(), "a\n b")


class FakeServer(http.server.BaseHTTPRequestHandler):
    """Answers like llama-server and, under /api/, like Ollama."""

    chat_request = None
    release = threading.Event()  # ends a stalled stream
    ps = show = None  # what Ollama's /api/ps and /api/show answer; set by Server.setUp
    ollama_requests = []  # the bodies posted to /api/chat

    def log_message(self, *args):
        pass

    def stall(self, first):
        """Send one piece of an answer, then keep the stream open without sending more."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        self.wfile.write(first)
        self.wfile.flush()
        FakeServer.release.wait(10)

    def ollama_chat(self, body):
        FakeServer.ollama_requests.append(body)
        if not body["messages"]:  # a request to load or unload the model
            self.reply(b'{"done": true}')
        elif body["messages"][-1]["content"] == "stall":
            self.stall(b'{"message": {"content": "Hel"}}\n')
        elif body["messages"][-1]["content"] == "fail":
            self.reply(b'{"error": "model crashed"}\n')
        elif body["messages"][-1]["content"] == "long":  # thinking that runs into the length limit
            lines = [{"message": {"content": "", "thinking": "hmm"}},
                     {"message": {"content": ""}, "done": True, "done_reason": "length", "prompt_eval_count": 7}]
            self.reply("".join(json.dumps(line) + "\n" for line in lines).encode(), "application/x-ndjson")
        else:
            lines = [{"message": {"content": "", "thinking": "let me think"}},
                     {"message": {"content": "Hel"}}, {"message": {"content": "lo"}},
                     {"message": {"content": ""}, "done": True, "prompt_eval_count": 7, "prompt_eval_duration": 30_000_000,
                      "eval_count": 2, "eval_duration": 100_000_000}]
            self.reply("".join(json.dumps(line) + "\n" for line in lines).encode(), "application/x-ndjson")

    def reply(self, body, kind="application/json"):
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            answer = {"models": [{"name": "small:1b", "size": 3_200_000_000}, {"name": "big:27b", "size": 8_300_000_000}]}
        elif self.path == "/api/ps":
            answer = {"models": FakeServer.ps}
        else:
            answer = {"default_generation_settings": {"n_ctx": 4096}, "model_path": "/models/demo.gguf"}
        self.reply(json.dumps(answer).encode())

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/tokenize":
            self.reply(json.dumps({"tokens": body["content"].split()}).encode())
            return
        if self.path == "/api/show":
            self.reply(json.dumps(FakeServer.show).encode())
            return
        if self.path == "/api/chat":
            self.ollama_chat(body)
            return
        if body["messages"][-1]["content"] == "stall":
            self.stall(b'data: {"choices": [{"delta": {"content": "Hel"}}]}\n\n')
            return
        if body["messages"][-1]["content"] == "slow":  # still reading the prompt: no answer, not even its headers
            FakeServer.release.wait(10)
            return
        if body["messages"][-1]["content"] == "long":  # thinking that runs into the length limit
            FakeServer.chat_request = body
            chunks = [{"choices": [{"delta": {"reasoning_content": "hmm"}}]},
                      {"choices": [{"delta": {}, "finish_reason": "length"}]}]
            stream = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
            self.reply(stream.encode(), "text/event-stream")
            return
        FakeServer.chat_request = body
        chunks = [{"choices": [{"delta": {"role": "assistant", "content": None}}]},
                  {"choices": [{"delta": {"reasoning_content": "thinking"}}]},
                  {"choices": [{"delta": {"content": "Hel"}}]},
                  {"choices": [{"delta": {"content": "lo"}}]},
                  {"choices": [], "timings": {"predicted_n": 2}}]
        stream = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        self.reply(stream.encode(), "text/event-stream")


class FakeOllama(FakeServer):
    """Like FakeServer, but answers llama-server's /props with an error, as Ollama does."""

    def do_GET(self):
        if self.path == "/props":
            self.send_error(404)
        else:
            super().do_GET()


class Server(InTempDir):
    def serve(self, handler=FakeServer):
        """Start a fake server and return its URL."""
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}"

    def setUp(self):
        super().setUp()
        self.url = self.serve()
        FakeServer.ps = [{"name": "other:1b", "context_length": 999}, {"name": "small:1b", "context_length": 32768}]
        FakeServer.show = {"capabilities": ["completion", "thinking"], "parameters": "temperature 1"}
        FakeServer.ollama_requests = []

    def test_models_come_server_by_server_each_asked_which_it_is(self):
        ollama, dead = self.serve(FakeOllama), "http://127.0.0.1:1"
        with mock.patch.object(tolken, "SERVERS", [ollama, dead, self.url]):  # the server that is not running is left out
            self.assertEqual([(model.label, model.detail, model.url) for model in tolken.models()],
                             [("ollama · small:1b", "3.2 GB", ollama), ("ollama · big:27b", "8.3 GB", ollama),
                              ("llama.cpp · demo", "4,096 tokens", self.url)])
        with mock.patch.object(tolken, "SERVERS", [self.url, ollama]):
            self.assertEqual([model.label for model in tolken.models()],
                             ["llama.cpp · demo", "ollama · small:1b", "ollama · big:27b"])
        with mock.patch.object(tolken, "SERVERS", [dead]):
            self.assertEqual(tolken.models(), [])

    def test_models_of_several_servers_of_each_kind(self):
        ollama, other, second = self.serve(FakeOllama), self.serve(FakeOllama), self.serve()
        with mock.patch.object(tolken, "SERVERS", [ollama, other, self.url, second]):
            found = tolken.models()
        self.assertEqual([model.url for model in found], [ollama] * 2 + [other] * 2 + [self.url, second])
        found[-1].enter()
        self.assertEqual(found[-1].url, second)
        self.assertEqual(tolken.Ollama("qwen3:8b", url="http://192.168.1.50:11434").label,
                         "ollama@192.168.1.50 · qwen3:8b")
        self.assertEqual(tolken.Llama(8192, "demo.gguf", "http://192.168.1.50:8080").label,
                         "llama.cpp@192.168.1.50 · demo")

    def test_ollama_model_loads_reports_its_size_and_unloads(self):
        model = tolken.Ollama("small:1b", url=self.url)
        model.enter()
        self.assertEqual((model.size, model.thinks), (32768, True))
        options = {**tolken.OPTIONS, "num_predict": tolken.answer_room(4096)}  # the size before loading
        self.assertEqual(FakeServer.ollama_requests, [{"model": "small:1b", "messages": [], "options": options}])
        FakeServer.ps = [{"name": "small:1b"}]  # an Ollama that does not report the size in use
        FakeServer.show = {"capabilities": ["completion"], "parameters": "num_ctx    2048\ntemperature 1"}
        model.enter()
        self.assertEqual((model.size, model.thinks), (2048, False))
        FakeServer.show = {}
        model.enter()
        self.assertEqual(model.size, 4096)
        model.leave()
        self.assertEqual(FakeServer.ollama_requests[-1], {"model": "small:1b", "messages": [], "keep_alive": 0})

    def test_ollama_chat_streams_and_reports_timings(self):
        seen, thought, ui, model = [], [], mock.Mock(), tolken.Ollama("small:1b", url=self.url)
        ui.timings, ui.thinking = seen.append, thought.append
        messages = [{"role": "user", "content": "hi"}]
        model.thinks = True
        self.assertEqual(model.chat(messages, ui), "Hello")  # the thinking text is not part of the answer
        self.assertEqual(thought, ["let me think"])
        self.assertEqual(seen, [{"cache_n": None, "prompt_n": 7, "prompt_ms": 30.0, "predicted_n": 2,
                                 "predicted_ms": 100.0}])  # Ollama does not say what was cached
        self.assertEqual(FakeServer.ollama_requests[-1],
                         {"model": "small:1b", "messages": messages, "stream": True, "think": False,
                          "options": {**tolken.OPTIONS, "num_predict": tolken.answer_room(model.size)}})
        with mock.patch.object(tolken, "THINK", "high"):
            model.chat(messages, ui)
        self.assertEqual(FakeServer.ollama_requests[-1]["think"], "high")
        model.thinks = False
        with mock.patch.object(tolken, "THINK", True):
            model.chat(messages, ui)
        self.assertNotIn("think", FakeServer.ollama_requests[-1])  # Ollama refuses it for a model that cannot think
        with self.assertRaisesRegex(OSError, "model crashed"):
            model.chat([{"role": "user", "content": "fail"}], ui)

    def test_both_servers_say_when_an_answer_was_cut_off(self):
        for model in (tolken.Ollama("small:1b", url=self.url), tolken.Llama(8192, url=self.url)):
            model.thinks = True
            session = tolken.Session(mock.Mock())
            for content, cut in (("long", True), ("hi", False)):
                session.cut = session.thought = False
                model.chat([{"role": "user", "content": content}], mock.Mock(), session)
                # Both answers of the fake server think; only the long one is stopped by the limit.
                self.assertEqual((session.cut, session.thought), (cut, True), (model.label, content))
        tolken.Ollama("small:1b", url=self.url).chat([{"role": "user", "content": "hi"}], mock.Mock())  # no session
        tolken.Llama(8192, url=self.url).chat([{"role": "user", "content": "long"}], mock.Mock(), think=False)
        self.assertFalse(FakeServer.chat_request["chat_template_kwargs"]["enable_thinking"])
        model = tolken.Ollama("small:1b", url=self.url)
        model.thinks = True
        with mock.patch.object(tolken, "THINK", True):
            model.chat([{"role": "user", "content": "hi"}], mock.Mock(), think=False)
        self.assertIs(FakeServer.ollama_requests[-1]["think"], False)

    def test_the_thinking_of_an_answer_is_kept_on_the_session(self):
        for model, thinking in ((tolken.Ollama("small:1b", url=self.url), "let me think"),
                                (tolken.Llama(8192, url=self.url), "thinking")):
            model.thinks = True
            session = tolken.Session(mock.Mock())
            self.assertEqual(model.chat([{"role": "user", "content": "hi"}], mock.Mock(), session), "Hello")
            self.assertEqual(session.thinking, thinking, model.label)

    def test_ollama_counts_learn_the_characters_per_token_from_its_calls(self):
        model, ui = tolken.Ollama("small:1b", url=self.url), mock.Mock()
        self.assertEqual(model.count([{"content": "x" * 20}, {"content": "y" * 10}]), 10)  # 3 until a call reports
        model.chat([{"role": "user", "content": "z" * 35}], ui)  # the fake server says 7 tokens: 5 a token
        self.assertAlmostEqual(model.chars_per_token, 4.5)  # less a tenth, to stay on the safe side
        self.assertEqual(model.count([{"content": "x" * 90}]), 20)
        model.chat([{"role": "user", "content": "z" * 70}], ui)  # 10 a token: no tokenizer gives that
        model.chat([{"role": "user", "content": "z" * 7, "images": ["aGk="]}], ui)  # the image's tokens are unknown
        self.assertAlmostEqual(model.chars_per_token, 4.5)

    def test_a_learned_ratio_lets_more_code_in(self):
        budgets = []
        with mock.patch.object(tolken, "search", lambda question, budget, *_: budgets.append(budget) or []):
            for ratio in (3, 4):
                model = FakeModel("m", 4000)
                model.chars_per_token = ratio
                session = tolken.Session(mock.Mock())
                session.model = model
                session.send("zzz")
        self.assertGreater(budgets[1], budgets[0])

    def test_context_setting_reaches_ollama_and_caps_llama(self):
        model = tolken.Ollama("small:1b", url=self.url)
        with mock.patch.object(tolken, "CONTEXT", 16384):
            model.enter()
            model.chat([{"role": "user", "content": "hi"}], mock.Mock())
            self.assertEqual([request["options"]["num_ctx"] for request in FakeServer.ollama_requests], [16384, 16384])
            self.assertEqual(tolken.Llama(8192).size, 8192)  # llama-server's window cannot be made larger
        with mock.patch.object(tolken, "CONTEXT", 4096):
            self.assertEqual(tolken.Llama(8192).size, 4096)

    def test_cancel_ends_a_stalled_ollama_call(self):
        FakeServer.release = threading.Event()
        self.addCleanup(FakeServer.release.set)
        session, result, model = tolken.Session(), [], tolken.Ollama("small:1b", url=self.url)
        call = threading.Thread(target=lambda: result.append(
            model.chat([{"role": "user", "content": "stall"}], tolken.PLAIN, session)))
        call.start()
        deadline = time.time() + 5
        while "Hel" not in self.printed.getvalue() and time.time() < deadline:
            time.sleep(0.01)
        session.cancel()
        call.join(3)
        self.assertFalse(call.is_alive())
        self.assertEqual(result, ["Hel"])

    def test_props_tokenize_and_streaming(self):
        messages = [{"role": "system", "content": "one two"}, {"role": "user", "content": "three"}]
        self.assertEqual(tolken.count(messages, self.url), 3)
        self.assertEqual(tolken.chat(messages, self.url), "Hello")
        self.assertEqual(self.printed.getvalue(), "thinking\nHello\n")  # the thinking text is not part of the answer
        self.assertEqual(FakeServer.chat_request,
                         {"messages": messages, "stream": True, "max_tokens": tolken.MAX_OUT, **tolken.OPTIONS,
                          "chat_template_kwargs": {"enable_thinking": False}})
        with mock.patch.object(tolken, "THINK", "low"):
            tolken.chat(messages, self.url)
        self.assertEqual(FakeServer.chat_request["chat_template_kwargs"],
                         {"enable_thinking": True, "reasoning_effort": "low"})

    def test_the_answer_gets_at_most_a_quarter_of_the_window(self):
        self.assertEqual([tolken.answer_room(size) for size in (4096, 8192, 65536)], [1024, 2000, 2000])
        with mock.patch.object(tolken, "MAX_OUT", 16000):
            self.assertEqual([tolken.answer_room(size) for size in (8192, 65536)], [2048, 16000])
            tolken.Llama(8192, url=self.url).chat([{"role": "user", "content": "hi"}])
            self.assertEqual(FakeServer.chat_request["max_tokens"], 2048)
            model = tolken.Ollama("small:1b", url=self.url)
            model.size = 65536
            self.assertEqual(model.options()["num_predict"], 16000)

    def test_cancel_ends_a_stalled_call(self):
        FakeServer.release = threading.Event()
        self.addCleanup(FakeServer.release.set)
        session, result = tolken.Session(), []
        call = threading.Thread(target=lambda: result.append(
            tolken.chat([{"role": "user", "content": "stall"}], self.url, tolken.PLAIN, session)))
        call.start()
        deadline = time.time() + 5
        while "Hel" not in self.printed.getvalue() and time.time() < deadline:
            time.sleep(0.01)
        started = time.time()
        session.cancel()
        call.join(3)
        self.assertFalse(call.is_alive())
        self.assertEqual(result, ["Hel"])
        self.assertLess(time.time() - started, 1)

    def test_cancel_ends_a_call_the_server_has_not_begun_to_answer(self):
        FakeServer.release = threading.Event()
        self.addCleanup(FakeServer.release.set)
        session, result = tolken.Session(), []

        def call():
            try:
                tolken.chat([{"role": "user", "content": "slow"}], self.url, tolken.PLAIN, session)
            except OSError as error:
                result.append(error)

        thread = threading.Thread(target=call)
        thread.start()
        deadline = time.time() + 5
        while session.sock is None and time.time() < deadline:
            time.sleep(0.01)
        started = time.time()
        session.cancel()
        thread.join(3)
        self.assertFalse(thread.is_alive())
        self.assertLess(time.time() - started, 1)
        self.assertEqual(len(result), 1)  # the call ends with an error, which send() takes for the cancelling
        self.assertIsNone(session.sock)

    def test_timings(self):
        seen = []
        ui = mock.Mock(timings=seen.append)
        tolken.chat([{"role": "user", "content": "hi"}], self.url, ui)
        self.assertEqual(seen, [{"predicted_n": 2}])


if __name__ == "__main__":
    unittest.main()
