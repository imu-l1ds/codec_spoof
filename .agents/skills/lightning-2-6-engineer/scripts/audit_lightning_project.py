#!/usr/bin/env python3
"""Deterministic, dependency-free audit for Lightning 2.6 projects."""

from __future__ import annotations

import argparse
import ast
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path

EXCLUDED = {
    ".git",
    ".test-deps",
    ".venv",
    "venv",
    "build",
    "dist",
    "logs",
    "__pycache__",
}
REMOVED_HOOKS = {"training_epoch_end", "validation_epoch_end", "test_epoch_end", "predict_epoch_end"}
PRIVATE_CLI = {
    "_run_subcommand",
    "_prepare_subcommand_kwargs",
    "_subcommand_method_arguments",
    "config_init",
}


@dataclass(order=True)
class Finding:
    severity: str
    code: str
    path: Path
    line: int
    message: str


class PythonAudit(ast.NodeVisitor):
    def __init__(self, path: Path) -> None:
        self.path = path
        self.findings: list[Finding] = []
        self.logged_metrics: set[str] = set()
        self.class_stack: list[ast.ClassDef] = []

    def add(self, severity: str, code: str, node: ast.AST, message: str) -> None:
        self.findings.append(Finding(severity, code, self.path, getattr(node, "lineno", 1), message))

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.class_stack.append(node)
        self.generic_visit(node)
        self.class_stack.pop()

    def visit_Import(self, node: ast.Import) -> None:
        if any(
            alias.name == "pytorch_lightning"
            or alias.name.startswith("pytorch_lightning.")
            for alias in node.names
        ):
            self.add("ERROR", "L265_IMPORT", node, "Use the Lightning 2.6 package namespace `lightning.pytorch`.")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module and (
            node.module == "pytorch_lightning"
            or node.module.startswith("pytorch_lightning.")
        ):
            self.add("ERROR", "L265_IMPORT", node, "Use the Lightning 2.6 package namespace `lightning.pytorch`.")
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.name in REMOVED_HOOKS:
            self.add(
                "ERROR",
                "L265_REMOVED_HOOK",
                node,
                f"`{node.name}` was removed; use the corresponding `on_*` hook.",
            )
        in_datamodule = any(
            "DataModule" in ast.unparse(base)
            for cls in self.class_stack
            for base in cls.bases
        )
        if in_datamodule and node.name == "prepare_data":
            for child in ast.walk(node):
                if isinstance(child, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                    targets = child.targets if isinstance(child, ast.Assign) else [child.target]
                    if any(
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "self"
                        for target in targets
                    ):
                        self.add(
                            "ERROR",
                            "L265_PREPARE_STATE",
                            child,
                            "Do not assign DataModule state in `prepare_data`; "
                            "assign it in `setup`.",
                        )
        self.generic_visit(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr in PRIVATE_CLI:
            self.add("ERROR", "L265_PRIVATE_API", node, f"`{node.attr}` is a private/internal LightningCLI contract.")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        name = ast.unparse(node.func)
        if name in {"os.system", "os.popen"}:
            self.add("ERROR", "L265_SHELL", node, "Do not run shell commands from the training lifecycle.")
        if isinstance(node.func, ast.Attribute) and node.func.attr == "cuda":
            self.add(
                "ERROR",
                "L265_DEVICE",
                node,
                "Let Trainer move modules and batches; avoid routine `.cuda()` calls.",
            )
        hard_coded_cuda = (
            name.endswith(".to")
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and str(node.args[0].value).startswith("cuda")
        )
        if hard_coded_cuda:
            self.add("ERROR", "L265_DEVICE", node, "Avoid a hard-coded CUDA transfer.")
        if (
            name.endswith(".log")
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        ):
            self.logged_metrics.add(node.args[0].value)
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str) and re.fullmatch(r"(?:train|val|test)/[A-Za-z0-9_.-]+", node.value):
            self.logged_metrics.add(node.value)


def iter_files(root: Path, suffix: str):
    for path in root.rglob(f"*{suffix}"):
        if not any(part in EXCLUDED for part in path.relative_to(root).parts):
            yield path


def read_monitors(root: Path) -> set[str]:
    monitors: set[str] = set()
    pattern = re.compile(r"^\s*monitor\s*:\s*['\"]?([^'\"#\s]+)", re.MULTILINE)
    for path in (*iter_files(root, ".yaml"), *iter_files(root, ".yml")):
        monitors.update(pattern.findall(path.read_text(encoding="utf-8")))
    return monitors


def audit(root: Path, target_version: str) -> list[Finding]:
    findings: list[Finding] = []
    logged: set[str] = set()
    py_files = list(iter_files(root, ".py"))
    for path in py_files:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (SyntaxError, UnicodeError) as exc:
            findings.append(Finding("ERROR", "PY_SYNTAX", path, getattr(exc, "lineno", 1) or 1, str(exc)))
            continue
        visitor = PythonAudit(path)
        visitor.visit(tree)
        findings.extend(visitor.findings)
        logged.update(visitor.logged_metrics)

    manifest = root / "pyproject.toml"
    if not manifest.is_file():
        findings.append(Finding("ERROR", "PROJECT_MANIFEST", manifest, 1, "Missing pyproject.toml."))
    else:
        try:
            data = tomllib.loads(manifest.read_text(encoding="utf-8"))
            deps = data.get("project", {}).get("dependencies", [])
            lightning = [dep for dep in deps if re.match(r"(?i)^lightning(?:\W|$)", dep)]
            if not lightning:
                findings.append(Finding("ERROR", "L265_DEP", manifest, 1, "Declare `lightning==2.6.5`."))
            elif not any(
                f"=={target_version}" in dep.replace(" ", "") for dep in lightning
            ):
                findings.append(
                    Finding(
                        "ERROR",
                        "L265_DEP",
                        manifest,
                        1,
                        f"Pin Lightning to `{target_version}`; found {lightning}.",
                    )
                )
        except (tomllib.TOMLDecodeError, UnicodeError) as exc:
            findings.append(Finding("ERROR", "PROJECT_MANIFEST", manifest, 1, str(exc)))

    tests = list(iter_files(root / "tests", ".py")) if (root / "tests").is_dir() else []
    if not tests:
        findings.append(Finding("ERROR", "PROJECT_TESTS", root / "tests", 1, "No Python tests found."))

    for monitor in read_monitors(root):
        if monitor not in logged:
            findings.append(
                Finding(
                    "ERROR",
                    "L265_MONITOR",
                    root,
                    1,
                    f"Configured monitor `{monitor}` is not an explicit `self.log` metric.",
                )
            )

    for path in (*iter_files(root, ".yaml"), *iter_files(root, ".yml")):
        text = path.read_text(encoding="utf-8")
        if re.search(r"^\s*accelerator\s*:\s*gpu\s*(?:#.*)?$", text, re.MULTILINE):
            findings.append(
                Finding(
                    "WARN",
                    "L265_PORTABILITY",
                    path,
                    1,
                    "Checked-in default hard-codes the GPU accelerator.",
                )
            )
        if re.search(r"^\s*max_epochs\s*:\s*-1\s*(?:#.*)?$", text, re.MULTILINE):
            findings.append(
                Finding(
                    "WARN",
                    "L265_BOUNDS",
                    path,
                    1,
                    "Training is unbounded by epochs.",
                )
            )
    return sorted(findings)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", type=Path, default=Path.cwd())
    parser.add_argument("--target-version", default="2.6.5")
    args = parser.parse_args()
    root = args.root.resolve()
    findings = audit(root, args.target_version)
    for item in findings:
        try:
            path = item.path.resolve().relative_to(root)
        except ValueError:
            path = item.path
        print(f"{item.severity} {item.code} {path}:{item.line} {item.message}")
    errors = sum(item.severity == "ERROR" for item in findings)
    warnings = sum(item.severity == "WARN" for item in findings)
    print(f"audit: {errors} error(s), {warnings} warning(s)")
    return int(errors > 0)


if __name__ == "__main__":
    sys.exit(main())
