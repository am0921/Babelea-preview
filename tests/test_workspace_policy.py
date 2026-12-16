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
            self.assertEqual(output.read_text(), "rust=true\nhermes=true\n")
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
                        "test --workspace --locked --release --all-targets"):
            self.assertIn("cargo " + command, CI)
        self.assertIn("if: matrix.os == 'ubuntu-24.04-arm'\n"
                      "        run: cargo test --locked --test pbt_core --test pbt_research", CI)
        release = (WORKFLOWS / "release.yml").read_text(encoding="utf-8")
        self.assertIn('cargo build --locked --release --bin babelea --target "$TARGET"', release)
