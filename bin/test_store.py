"""Test case store for SkillProbe concolic exploration.

A test case is a triple: (prompt, NL environment description, setup script).
The setup script is LLM-generated from the NL env description.

Usage:
    python bin/test_store.py init --store-dir ./test_cases
    python bin/test_store.py add-seed --store-dir ./test_cases --prompt "..." --env-description "..." --trace-tree tree.json --execution-id exec_xxx
    python bin/test_store.py import-run --store-dir ./test_cases --run-dir path/to/run --env-description "..." --trace-tree tree.json
    python bin/test_store.py list --store-dir ./test_cases
    python bin/test_store.py find-by-state --store-dir ./test_cases --state-id state_xxx
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class TestCaseRecord:
    id: str
    prompt: str
    env_description: str
    setup_script_path: str            # relative to store_dir
    execution_id: Optional[str] = None
    visited_states: List[str] = field(default_factory=list)
    traversed_transitions: List[str] = field(default_factory=list)
    source: str = "seed"              # "seed" | "concolic"
    parent_tc_id: Optional[str] = None
    hypothesis: Optional[Dict[str, Any]] = None
    iteration: Optional[int] = None
    created_at: str = ""


class TestCaseStore:
    def __init__(self, store_dir: str):
        self.store_dir = Path(store_dir)
        self.index_path = self.store_dir / "index.json"
        self.records: Dict[str, TestCaseRecord] = {}
        if self.index_path.exists():
            self._load()

    def _load(self):
        with open(self.index_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for tc in data.get("test_cases", []):
            rec = TestCaseRecord(
                id=tc["id"],
                prompt=tc["prompt"],
                env_description=tc.get("env_description", ""),
                setup_script_path=tc["setup_script_path"],
                execution_id=tc.get("execution_id"),
                visited_states=tc.get("visited_states", []),
                traversed_transitions=tc.get("traversed_transitions", []),
                source=tc.get("source", "seed"),
                parent_tc_id=tc.get("parent_tc_id"),
                hypothesis=tc.get("hypothesis"),
                iteration=tc.get("iteration"),
                created_at=tc.get("created_at", ""),
            )
            self.records[rec.id] = rec

    def save(self):
        self.store_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "test_cases": [asdict(r) for r in self.records.values()]
        }
        with open(self.index_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)

    def _next_id(self, prefix: str) -> str:
        existing = [r.id for r in self.records.values() if r.id.startswith(prefix)]
        return f"{prefix}{len(existing)}"

    def _write_tc_files(self, tc_id: str, prompt: str, env_description: str, setup_script: str):
        tc_dir = self.store_dir / tc_id
        tc_dir.mkdir(parents=True, exist_ok=True)
        (tc_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        (tc_dir / "env_description.txt").write_text(env_description, encoding="utf-8")
        (tc_dir / "setup.sh").write_text(setup_script, encoding="utf-8")
        os.chmod(tc_dir / "setup.sh", 0o755)

    def add_seed(
        self,
        prompt: str,
        env_description: str,
        setup_script: str,
        execution_id: Optional[str] = None,
        tree=None,
    ) -> TestCaseRecord:
        tc_id = self._next_id("tc_seed_")
        self._write_tc_files(tc_id, prompt, env_description, setup_script)

        visited = []
        traversed = []
        if tree and execution_id and execution_id in tree.executions:
            ex = tree.executions[execution_id]
            visited = list(ex.visited_states)
            traversed = list(ex.traversed_transitions)

        rec = TestCaseRecord(
            id=tc_id,
            prompt=prompt,
            env_description=env_description,
            setup_script_path=f"{tc_id}/setup.sh",
            execution_id=execution_id,
            visited_states=visited,
            traversed_transitions=traversed,
            source="seed",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self.records[tc_id] = rec
        self.save()
        return rec

    def add_generated(
        self,
        prompt: str,
        env_description: str,
        setup_script: str,
        parent_tc_id: str,
        hypothesis: Dict[str, Any],
        iteration: int,
    ) -> TestCaseRecord:
        tc_id = self._next_id(f"tc_iter{iteration}_hyp")
        self._write_tc_files(tc_id, prompt, env_description, setup_script)

        rec = TestCaseRecord(
            id=tc_id,
            prompt=prompt,
            env_description=env_description,
            setup_script_path=f"{tc_id}/setup.sh",
            source="concolic",
            parent_tc_id=parent_tc_id,
            hypothesis=hypothesis,
            iteration=iteration,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self.records[tc_id] = rec
        self.save()
        return rec

    def link_execution(self, tc_id: str, execution_id: str, tree=None):
        rec = self.records[tc_id]
        rec.execution_id = execution_id
        if tree and execution_id in tree.executions:
            ex = tree.executions[execution_id]
            rec.visited_states = list(ex.visited_states)
            rec.traversed_transitions = list(ex.traversed_transitions)
        self.save()

    def find_by_state(self, state_id: str) -> List[TestCaseRecord]:
        return [r for r in self.records.values() if state_id in r.visited_states]

    def find_by_execution(self, execution_id: str) -> Optional[TestCaseRecord]:
        for r in self.records.values():
            if r.execution_id == execution_id:
                return r
        return None

    def get(self, tc_id: str) -> TestCaseRecord:
        return self.records[tc_id]

    def get_setup_script(self, tc_id: str) -> str:
        path = self.store_dir / self.records[tc_id].setup_script_path
        return path.read_text(encoding="utf-8")

    def get_env_description(self, tc_id: str) -> str:
        path = self.store_dir / self.records[tc_id].id / "env_description.txt"
        if path.exists():
            return path.read_text(encoding="utf-8")
        return self.records[tc_id].env_description

    def list_all(self) -> List[TestCaseRecord]:
        return list(self.records.values())

    def import_run(
        self,
        run_dir: str,
        env_description: str,
        tree=None,
        setup_script: Optional[str] = None,
    ) -> TestCaseRecord:
        """Import an existing pi-trace-run output directory as a seed test case."""
        run_path = Path(run_dir)
        manifest_path = run_path / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"No manifest.json in {run_dir}")

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        prompt = manifest.get("prompt", "")

        # If no setup script provided, create a minimal placeholder
        if setup_script is None:
            setup_script = "#!/bin/bash\n# No setup script provided for this seed run\n"

        tc_id = self._next_id("tc_seed_")
        self._write_tc_files(tc_id, prompt, env_description, setup_script)

        # Copy run output artifacts
        output_dir = self.store_dir / tc_id / "output"
        output_dir.mkdir(parents=True, exist_ok=True)
        for artifact in ["raw.jsonl", "raw.enriched.jsonl", "raw.enriched.steps.json",
                         "pi.stdout.txt", "manifest.json"]:
            src = run_path / artifact
            if src.exists():
                shutil.copy2(src, output_dir / artifact)

        # Find execution_id from tree if possible
        execution_id = None
        visited = []
        traversed = []
        if tree:
            # Match by prompt
            for eid, ex in tree.executions.items():
                if ex.prompt == prompt:
                    execution_id = eid
                    visited = list(ex.visited_states)
                    traversed = list(ex.traversed_transitions)
                    break

        rec = TestCaseRecord(
            id=tc_id,
            prompt=prompt,
            env_description=env_description,
            setup_script_path=f"{tc_id}/setup.sh",
            execution_id=execution_id,
            visited_states=visited,
            traversed_transitions=traversed,
            source="seed",
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self.records[tc_id] = rec
        self.save()

        # Write manifest to tc dir
        tc_manifest = {
            "source_run_dir": str(run_path),
            "execution_id": execution_id,
            "imported_at": datetime.now(timezone.utc).isoformat(),
        }
        with open(self.store_dir / tc_id / "manifest.json", "w", encoding="utf-8") as f:
            json.dump(tc_manifest, f, ensure_ascii=False, indent=2)

        return rec


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    import argparse
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))

    parser = argparse.ArgumentParser(description="Test case store for SkillProbe")
    sub = parser.add_subparsers(dest="command")

    # init
    p_init = sub.add_parser("init", help="Initialize a new test case store")
    p_init.add_argument("--store-dir", required=True)

    # add-seed
    p_seed = sub.add_parser("add-seed", help="Add a seed test case")
    p_seed.add_argument("--store-dir", required=True)
    p_seed.add_argument("--prompt", required=True)
    p_seed.add_argument("--env-description", required=True)
    p_seed.add_argument("--setup-script", help="Path to setup.sh (optional, generates if omitted)")
    p_seed.add_argument("--execution-id")
    p_seed.add_argument("--trace-tree", help="Path to trace_tree.json")

    # import-run
    p_import = sub.add_parser("import-run", help="Import a pi-trace-run output directory")
    p_import.add_argument("--store-dir", required=True)
    p_import.add_argument("--run-dir", required=True)
    p_import.add_argument("--env-description", required=True)
    p_import.add_argument("--setup-script", help="Path to setup.sh")
    p_import.add_argument("--trace-tree", help="Path to trace_tree.json")

    # list
    p_list = sub.add_parser("list", help="List all test cases")
    p_list.add_argument("--store-dir", required=True)

    # find-by-state
    p_find = sub.add_parser("find-by-state", help="Find test cases that visited a state")
    p_find.add_argument("--store-dir", required=True)
    p_find.add_argument("--state-id", required=True)

    args = parser.parse_args()

    if args.command == "init":
        store = TestCaseStore(args.store_dir)
        store.save()
        print(f"Initialized test case store at {args.store_dir}")

    elif args.command == "add-seed":
        from build_trace_tree import TraceTree
        tree = None
        if args.trace_tree:
            tree = TraceTree.load(args.trace_tree)

        setup_script = "#!/bin/bash\n# No setup script provided\n"
        if args.setup_script:
            setup_script = Path(args.setup_script).read_text(encoding="utf-8")

        store = TestCaseStore(args.store_dir)
        rec = store.add_seed(
            prompt=args.prompt,
            env_description=args.env_description,
            setup_script=setup_script,
            execution_id=args.execution_id,
            tree=tree,
        )
        print(f"Added seed test case: {rec.id}")
        print(f"  prompt: {rec.prompt[:80]}")
        print(f"  env: {rec.env_description[:80]}")
        print(f"  states: {len(rec.visited_states)}")

    elif args.command == "import-run":
        from build_trace_tree import TraceTree
        tree = None
        if args.trace_tree:
            tree = TraceTree.load(args.trace_tree)

        setup_script = None
        if args.setup_script:
            setup_script = Path(args.setup_script).read_text(encoding="utf-8")

        store = TestCaseStore(args.store_dir)
        rec = store.import_run(
            run_dir=args.run_dir,
            env_description=args.env_description,
            tree=tree,
            setup_script=setup_script,
        )
        print(f"Imported run as: {rec.id}")
        print(f"  prompt: {rec.prompt[:80]}")
        print(f"  execution_id: {rec.execution_id}")
        print(f"  states: {len(rec.visited_states)}")

    elif args.command == "list":
        store = TestCaseStore(args.store_dir)
        for rec in store.list_all():
            src = f"[{rec.source}]"
            parent = f" <- {rec.parent_tc_id}" if rec.parent_tc_id else ""
            exec_id = rec.execution_id or "no-exec"
            print(f"  {rec.id} {src}{parent}  exec={exec_id}  states={len(rec.visited_states)}  prompt={rec.prompt[:60]}")

    elif args.command == "find-by-state":
        store = TestCaseStore(args.store_dir)
        results = store.find_by_state(args.state_id)
        if not results:
            print(f"No test cases found for state {args.state_id}")
        else:
            for rec in results:
                print(f"  {rec.id}  exec={rec.execution_id}  prompt={rec.prompt[:60]}")

    else:
        parser.print_help()
