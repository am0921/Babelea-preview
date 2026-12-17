"""Run the CI dependency guard against isolated copies of the workspace manifests."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github/workflows"
CI = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
FILTER = textwrap.dedent(CI.split("python3 -I - <<'PY'\n", 1)[1].split("\n          PY\n", 1)[0])


@unittest.skipIf(sys.version_info < (3, 11), "CI uses Python 3.11+ tomllib")
class WorkspacePolicy(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.manifests = []
        for source in [ROOT / "Cargo.toml", *ROOT.glob("crates/*/Cargo.toml")]:
            path = self.root / source.relative_to(ROOT)
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, path)
            self.manifests.append(path)

    def check_guard(self, valid=False):
        output = self.root / "output"
        result = subprocess.run(
            [sys.executable, "-I", "-"], input=FILTER, cwd=self.root, text=True,
            capture_output=True, env=dict(os.environ, GITHUB_EVENT_NAME="push", GITHUB_OUTPUT=str(output)),
        )
        if valid:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(output.read_text(), "rust=true\nhermes=true\ncross_os=true\n")
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(output.exists())

    def test_current_workspace(self):
        self.check_guard(valid=True)

    def test_forbidden_inputs_in_each_package(self):
        for path in self.manifests:
            original = path.read_text()
            for table in ("dev-dependencies", "build-dependencies", "dev_dependencies",
                          "build_dependencies", "target.'cfg(unix)'.dependencies"):
                with self.subTest(path=path, table=table):
                    path.write_text(original + f'\n[{table}]\nother = "1"\n')
                    self.check_guard()
            for section, value in (("package", 'build = "custom.rs"'),
                                   ("dependencies", 'other = "1"'),
                                   ("dependencies", 'babelea-extra = { path = "../extra" }')):
                with self.subTest(path=path, value=value):
                    path.write_text(original.replace(f"[{section}]", f"[{section}]\n{value}"))
                    self.check_guard()
            path.write_text(original)
            for name in ("build.rs", ".cargo"):
                with self.subTest(path=path, name=name):
                    forbidden = path.parent / name
                    forbidden.touch()
                    self.check_guard()
                    forbidden.unlink()

    def test_aliases_and_workspace_overrides(self):
        path = self.root / "Cargo.toml"
        original = path.read_text()
        for change in (
            original.replace('members = [', 'members = ["crates/extra", '),
            original.replace('path = "crates/babelea-core"', 'path = "other"'),
            original.replace('path = "crates/babelea-core"', 'package = "other"'),
            original + '\n[workspace.dependencies]\nother = "1"\n',
            original + '\n[patch.crates-io]\ntiktoken-rs = { path = "other" }\n',
        ):
            path.write_text(change)
            self.check_guard()
        path.write_text(original)
        core = self.root / "crates/babelea-core/Cargo.toml"
        core.write_text(core.read_text().replace('= "0.7"', '= { package = "other", version = "0.7" }'))
        self.check_guard()

    def test_workspace_and_release_commands(self):
        for command in ("clippy --workspace --locked --all-targets -- -D warnings",
                        "check --workspace --locked --all-targets",
                        "test --workspace --locked --profile ci --all-targets"):
            self.assertIn("cargo " + command, CI)
        self.assertIn("cache-all-crates: true", CI)
        release = (WORKFLOWS / "release.yml").read_text(encoding="utf-8")
        self.assertIn('cargo build --locked --release --bin babelea --target "$TARGET"', release)

    def git(self, *args):
        return subprocess.check_output(
            ["git", "-c", "user.name=CI", "-c", "user.email=ci@example.invalid", *args],
            cwd=self.root, text=True,
        ).strip()

    def revision(self, name, content):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        self.git("add", "--", name)
        self.git("commit", "-qm", name)
        return self.git("rev-parse", "HEAD")

    def selections(self, base, event="push"):
        output = self.root / "output"
        output.write_text("")
        subprocess.run(
            [sys.executable, "-I", "-"], input=FILTER, cwd=self.root, text=True,
            capture_output=True, check=True,
            env=dict(os.environ, GITHUB_EVENT_NAME=event, PUSH_BEFORE=base, GITHUB_OUTPUT=str(output)),
        )
        return dict(line.split("=") for line in output.read_text().splitlines())

    def test_push_uses_full_range_or_runs_everything(self):
        self.assertIn("fetch-depth: 0", CI)
        self.assertIn("PUSH_BEFORE: ${{ github.event.before }}", CI)
        self.git("init", "-q")
        base = self.revision("README.md", "before")
        middle = self.revision("src/main.rs", "fn main() {}")
        self.revision("README.md", "after")
        self.assertEqual(self.selections(middle)["cross_os"], "false")
        for before in [base, "", "0" * 40, "f" * 40]:
            with self.subTest(before=before):
                self.assertEqual(self.selections(before), dict(rust="true", hermes="true", cross_os="true"))

    def test_cross_os_platform_changes(self):
        self.git("init", "-q")
        self.revision("README.md", "before")
        for marker in ["windows", "unix", "not(unix)", 'target_os = "linux"']:
            self.revision("src/helper.rs", f"#[cfg({marker})]\nfn helper() {{}}")
            self.assertEqual(self.selections("", "pull_request")["cross_os"], "true")
        self.revision("src/helper.rs", "fn helper() {}")
        self.assertEqual(self.selections("", "pull_request")["cross_os"], "true")
        self.revision("src/helper.rs", "fn helper() { return; }")
        self.assertEqual(self.selections("", "pull_request")["cross_os"], "false")
        self.revision("src/helper.rs", '#[cfg(any(windows, target_os = "freebsd"))]\nfn helper() {}')
        self.assertEqual(self.selections("", "pull_request")["cross_os"], "true")
        self.revision("src/helper.rs", "#[cfg(windows)]\nfn helper() {}")
        self.revision("src/helper.rs", "fn helper() {}")
        self.assertEqual(self.selections("", "pull_request")["cross_os"], "true")
        for path in ("crates/new/Cargo.toml", "crates/babelea-core/src/bpack.rs",
                     "crates/babelea-research/src/research/resident.rs", ".github/workflows/scorecard.yml"):
            self.revision(path, "changed")
            self.assertEqual(self.selections("", "pull_request")["cross_os"], "true")

    def test_deleted_binary_classified_platform_source(self):
        self.git("init", "-q")
        base = self.revision("src/platform.rs", "// \0\n#[cfg(windows)]\nfn helper() {}")
        self.git("rm", "-q", "src/platform.rs")
        self.git("commit", "-qm", "remove platform helper")
        self.assertEqual(self.selections(base)["cross_os"], "true")

    def test_ci_gate_checks_raw_outputs_and_exact_results(self):
        gate = CI.split("\n  ci-gate:", 1)[1]
        script = textwrap.dedent(gate.split("run: |\n", 1)[1])
        for name in ("RUST", "HERMES", "CROSS_OS"):
            self.assertIn(name + "_OUT: ${{ needs.changes.outputs." + name.lower() + " }}", gate)

        def passes(env):
            return subprocess.run(["bash", "-e", "-c", script], env=dict(os.environ, **env),
                                  capture_output=True).returncode == 0

        for rust, hermes, cross in [(False, False, False), (False, True, False),
                                    (True, True, False), (True, True, True), (False, False, True)]:
            def expected(selected):
                return "success" if selected else "skipped"
            env = dict(CHANGES="success", RUST_OUT=str(rust).lower(), HERMES_OUT=str(hermes).lower(),
                       CROSS_OS_OUT=str(cross).lower(), LINT=expected(rust), MSRV=expected(rust),
                       TEST=expected(rust or hermes), CROSS_OS=expected(cross))
            self.assertTrue(passes(env))
            for key, value in env.items():
                invalid = ["", "TRUE", "invalid"] if key.endswith("_OUT") else [
                    "failure", "cancelled", "skipped" if value == "success" else "success"]
                for bad in invalid:
                    self.assertFalse(passes({**env, key: bad}), (env, key, bad))
