"""Architectural integrity, strict DAG, and open-source cleanliness gates for poliact."""
from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path
import re


SRC_ROOT = Path(__file__).resolve().parents[2] / "src"
SRC_POLIACT = SRC_ROOT / "poliact"
SRC_HARNESS = SRC_ROOT / "poliact_harness"


def _module_name(py_file: Path) -> str:
    rel = py_file.relative_to(SRC_ROOT).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _build_import_graph(pkg_root: Path) -> dict[str, set[str]]:
    py_files = sorted(pkg_root.rglob("*.py"))
    all_mods = {_module_name(p) for p in py_files}
    graph: dict[str, set[str]] = {m: set() for m in all_mods}
    for py_file in py_files:
        mod = _module_name(py_file)
        pkg_parts = mod.split(".") if py_file.name == "__init__.py" else mod.split(".")[:-1]
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    target = alias.name
                    if target in all_mods and target != mod:
                        graph[mod].add(target)
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    base = pkg_parts[: len(pkg_parts) - (node.level - 1)]
                    if node.module:
                        cand = ".".join([*base, node.module])
                        if cand in all_mods and cand != mod:
                            graph[mod].add(cand)
                        for alias in node.names:
                            sub = f"{cand}.{alias.name}"
                            if sub in all_mods and sub != mod:
                                graph[mod].add(sub)
                    else:
                        for alias in node.names:
                            cand = ".".join([*base, alias.name])
                            if cand in all_mods and cand != mod:
                                graph[mod].add(cand)
                elif node.module:
                    if node.module in all_mods and node.module != mod:
                        graph[mod].add(node.module)
    return graph


def _tarjan_sccs(graph: dict[str, set[str]]) -> list[list[str]]:
    index = 0
    indices: dict[str, int] = {}
    lowlink: dict[str, int] = {}
    stack: list[str] = []
    on_stack: set[str] = set()
    sccs: list[list[str]] = []

    def strongconnect(node: str) -> None:
        nonlocal index
        indices[node] = index
        lowlink[node] = index
        index += 1
        stack.append(node)
        on_stack.add(node)
        for nxt in sorted(graph.get(node, ())):
            if nxt not in graph:
                continue
            if nxt not in indices:
                strongconnect(nxt)
                lowlink[node] = min(lowlink[node], lowlink[nxt])
            elif nxt in on_stack:
                lowlink[node] = min(lowlink[node], indices[nxt])
        if lowlink[node] == indices[node]:
            comp: list[str] = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == node:
                    break
            sccs.append(comp)

    for n in sorted(graph):
        if n not in indices:
            strongconnect(n)
    return sccs


def test_poliact_import_graph_is_strict_dag() -> None:
    """Every module in src/poliact must form a strict DAG with zero circular dependencies."""
    graph = _build_import_graph(SRC_POLIACT)
    assert len(graph) >= 20
    cycles = [comp for comp in _tarjan_sccs(graph) if len(comp) > 1]
    assert cycles == [], f"Circular dependencies found in src/poliact: {cycles}"


def test_poliact_harness_import_graph_is_strict_dag() -> None:
    """Every module in src/poliact_harness must form a strict DAG and decouple evaluator from training broker."""
    graph = _build_import_graph(SRC_HARNESS)
    assert len(graph) >= 15
    cycles = [comp for comp in _tarjan_sccs(graph) if len(comp) > 1]
    assert cycles == [], f"Circular dependencies found in src/poliact_harness: {cycles}"
    assert "poliact_harness.broker" not in graph.get("poliact_harness.evaluator", set())


def test_poliact_zero_simulator_or_harness_imports() -> None:
    """src/poliact must never import simulators or the evaluation harness."""
    forbidden = {"robomme", "robomme_plus", "mani_skill", "poliact_harness", "mujoco", "robosuite", "libero", "bddl"}
    hits: list[str] = []
    for py_file in sorted(SRC_POLIACT.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top in forbidden:
                        hits.append(f"{py_file.relative_to(SRC_POLIACT)}:{node.lineno}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top in forbidden:
                    hits.append(f"{py_file.relative_to(SRC_POLIACT)}:{node.lineno}: from {node.module}")
    assert hits == [], f"Forbidden external framework/simulator imports in src/poliact:\n" + "\n".join(hits)


def test_poliact_zero_task_names_or_internal_tags() -> None:
    """src/poliact must remain strictly task-agnostic and free of internal round tags or hacks."""
    task_pattern = re.compile(
        r"\b(BinFill|ButtonUnmask|ButtonUnmaskSwap|InsertPeg|MoveCube|PatternLock|"
        r"PickHighlight|PickXtimes|RouteStick|StopCube|SwingXtimes|"
        r"VideoPlaceButton|VideoPlaceOrder|VideoRepick|VideoUnmask|VideoUnmaskSwap|T\d\d_[A-Za-z]+)\b"
    )
    tag_pattern = re.compile(r"(legacy_parameters|\bPG-SPT\b|\bR18\b|\bR31\b|\bR43\b|\bTODO\b|\bFIXME\b|\bHACK\b)")
    hits: list[str] = []
    for py_file in sorted(SRC_POLIACT.rglob("*.py")):
        rel = py_file.relative_to(SRC_POLIACT)
        for lineno, line in enumerate(py_file.read_text(encoding="utf-8").splitlines(), 1):
            if task_pattern.search(line) or tag_pattern.search(line):
                hits.append(f"{rel}:{lineno}: {line.strip()[:120]}")
    assert hits == [], f"Task names or internal tags found in src/poliact:\n" + "\n".join(hits)
