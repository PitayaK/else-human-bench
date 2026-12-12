import unittest

from parsers.common import make_step


class StaticToolPaths(unittest.TestCase):
    def shell(self, cmd):
        return make_step("Bash", {"command": cmd}, "2026-05-01T00:00:00Z", "/work")

    def test_cwd_and_quoted_literals(self):
        step = self.shell("cd 'my project' 2>/dev/null && cat 'status old.md' && echo '>' >> docs/README.md")
        self.assertEqual(step["read_paths"], ["/work/my project/status old.md"])
        self.assertEqual(step["write_paths"], ["/work/my project/docs/README.md"])
        self.assertEqual(self.shell("echo '>' README.md")["write_paths"], [])

    def test_embedded_programs_and_masked_branches(self):
        for cmd in ("test -f README.md || touch README.md", "false && touch README.md; true",
                    "cat docs/STATUS.md | head", "python3 -c 'echo > README.md'", "node -e 'console.log(1)'"):
            with self.subTest(cmd=cmd):
                self.assertEqual(self.shell(cmd)["target_paths"], [])
        self.assertEqual(self.shell("python3 - script.py")["invoked_paths"], [])
        self.assertEqual(self.shell("python3 scripts/report.py input.txt")["invoked_paths"], ["/work/scripts/report.py"])

    def test_heredoc_and_pseudo_devices(self):
        self.assertEqual(self.shell("cat > docs/notes.md <<'EOF'\ntouch invented.md\nEOF")["write_paths"],
                         ["/work/docs/notes.md"])
        self.assertEqual(self.shell("python3 - <<'PY' >/dev/null\ncat > bogus.md\nPY")["target_paths"], [])
        self.assertEqual(self.shell("cat <<EOF\nhello\nEOF\nfalse || touch spec.md")["target_paths"], [])

    def test_filename_patterns_are_not_file_reads(self):
        self.assertEqual(self.shell("rg --files --glob SKILL.md .")["read_paths"], [])
        self.assertEqual(self.shell("rg -g SKILL.md -n skill .")["read_paths"], [])
        self.assertEqual(self.shell("rg -e SKILL.md actual.md")["read_paths"], ["/work/actual.md"])
        self.assertEqual(self.shell("sed -n '1,2p' STATUS.md")["read_paths"], ["/work/STATUS.md"])
        self.assertEqual(make_step("ReadMediaFile", {"path":"art.png"}, "", "/work")["read_paths"], ["/work/art.png"])

    def test_pending_terminal_receipt_has_no_success_evidence(self):
        from parsers.common import finish_step
        for receipt in (None, "Process running with session ID 123", {"session_id":123, "exit_code":None},
                        [{"type":"text", "text":"Process running with session ID 123"}]):
            step = make_step("exec_command", {"cmd":"touch README.md"}, "", "/work")
            self.assertEqual(finish_step(step, receipt)["outcome"], "unknown")
        step = make_step("Write", {"file_path":"README.md"}, "", "/work")
        self.assertEqual(finish_step(step, None, failed=False)["outcome"], "success")

    def test_native_exit_status_takes_precedence_over_diagnostics_in_stdout(self):
        from parsers.common import finish_step
        for line in ("Exit code: 1", "Process running with session ID 123"):
            with self.subTest(line=line):
                step = make_step("exec_command", {"cmd":"cat sample.txt"}, "", "/work")
                self.assertEqual(finish_step(step, {"exit_code":0, "output":line})["outcome"], "success")
                step = make_step("exec_command", {"cmd":"cat sample.txt"}, "", "/work")
                body = f"Process exited with code 0\nOutput:\n{line}"
                self.assertEqual(finish_step(step, body)["outcome"], "success")

    def test_wrapped_shell_requires_a_completed_inner_receipt(self):
        from parsers.common import finish_step
        js = 'text(await tools.exec_command({cmd:`touch README.md`,workdir:"/work",max_output_tokens:200}))'
        def wrapper():
            return make_step("exec", js, "2026-05-01T00:00:00Z", "/elsewhere")
        def receipt(record):
            return [{"type": "input_text", "text": "Script completed\nOutput:"},
                    {"type": "input_text", "text": record}]
        step = wrapper()
        self.assertEqual((step["is_write"], step["outcome"]), (False, "unknown"))
        finish_step(step, receipt('{"chunk_id":"c","session_id":99}'))
        self.assertEqual((step["is_write"], step["outcome"]), (False, "unknown"))
        failed = finish_step(wrapper(), receipt('{"chunk_id":"c","exit_code":1}'))
        self.assertEqual((failed["is_write"], failed["outcome"]), (False, "error"))
        success = finish_step(wrapper(), receipt('{"chunk_id":"c","exit_code":0}'))
        self.assertEqual((success["write_paths"], success["outcome"]), (["/work/README.md"], "success"))
        for opaque in [js + ';' + js, js.replace('README.md', '${path}'), js.replace('text(', 'if (false) text(')]:
            s = finish_step(make_step("exec", opaque, "", "/work"), receipt('{"chunk_id":"c","exit_code":0}'))
            self.assertEqual((s["is_write"], s["outcome"]), (False, "unknown"))
