"""Execution verification for SkillProbe.

Three-layer verification:
1. Skill-level contracts (derived once per skill, stored as contracts.md)
2. Test-case-level success criteria (derived per test case before execution)
3. Post-execution verification (checks run in Docker + LLM judgment)

Usage:
    # Derive contracts for a skill
    python bin/verify_execution.py derive-contracts --skill ./skills/my-helper

    # Derive success criteria for a test case
    python bin/verify_execution.py derive-criteria \\
        --skill ./skills/my-helper \\
        --prompt "inspect this repo" \\
        --env-description "Python repo with main.py"

    # Verify an execution (run checks + judge)
    python bin/verify_execution.py verify \\
        --skill ./skills/my-helper \\
        --criteria ./criteria.json \\
        --run-dir ./test_cases/tc_seed_0/output/2026-...
"""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from llm_client import chat_completion_json
from prompts import (
    contract_derivation_prompt,
    success_criteria_prompt,
    verification_judgment_prompt,
)


CONTRACTS_FILENAME = "contracts.md"


# ============================================================
# Layer 1: Skill-level contracts
# ============================================================

def _find_skill_doc(skill_path: str) -> Optional[str]:
    """Find and read the skill's documentation."""
    skill_dir = Path(skill_path)
    for name in ["SKILL.md", "skill.md", "README.md"]:
        doc_path = skill_dir / name
        if doc_path.exists():
            return doc_path.read_text(encoding="utf-8")
    return None


def _contracts_path(skill_path: str) -> Path:
    return Path(skill_path) / CONTRACTS_FILENAME


def load_or_derive_contracts(skill_path: str) -> Dict[str, Any]:
    """Load existing contracts or derive them from skill documentation.

    Stores the result as contracts.md next to the skill's SKILL.md.
    Returns the contracts as a dict.
    """
    contracts_path = _contracts_path(skill_path)

    # Check for existing contracts
    if contracts_path.exists():
        content = contracts_path.read_text(encoding="utf-8")
        if content.strip():
            # Parse the JSON block from the markdown
            contracts = _parse_contracts_md(content)
            if contracts:
                print(f"  [contracts] Loaded from {contracts_path}")
                return contracts

    # Derive from skill documentation
    skill_doc = _find_skill_doc(skill_path)
    if not skill_doc:
        print(f"  [contracts] No skill documentation found in {skill_path}")
        return {}

    print(f"  [contracts] Deriving from skill documentation...")
    messages = contract_derivation_prompt(skill_doc)
    try:
        contracts = chat_completion_json(messages)
    except Exception as e:
        print(f"  [contracts] LLM call failed: {e}")
        return {}

    # Save as readable markdown with embedded JSON
    md_content = _format_contracts_md(contracts)
    contracts_path.write_text(md_content, encoding="utf-8")
    print(f"  [contracts] Saved to {contracts_path}")

    return contracts


def _format_contracts_md(contracts: Dict[str, Any]) -> str:
    """Format contracts dict as readable markdown."""
    lines = ["# Execution Contracts\n"]

    summary = contracts.get("summary", "")
    if summary:
        lines.append(f"{summary}\n")

    # Artifact types
    artifact_types = contracts.get("artifact_types", [])
    if artifact_types:
        lines.append("## Artifact Types\n")
        for at in artifact_types:
            lines.append(f"- {at}")
        lines.append("")

    # Invariants
    invariants = contracts.get("invariants", [])
    if invariants:
        lines.append("## Invariants\n")
        for inv in invariants:
            sev = inv.get("severity", "warning").upper()
            lines.append(f"- **[{sev}]** `{inv.get('id', '')}`: {inv.get('description', '')}")
        lines.append("")

    # Generic checks
    checks = contracts.get("generic_checks", [])
    if checks:
        lines.append("## Generic Checks\n")
        for chk in checks:
            lines.append(f"- `{chk.get('id', '')}` ({chk.get('check_type', 'custom')}): {chk.get('description', '')}")
            lines.append(f"  ```bash\n  {chk.get('command', '')}\n  ```")
        lines.append("")

    # Embed raw JSON for machine parsing
    lines.append("<!-- contracts-json")
    lines.append(json.dumps(contracts, ensure_ascii=False, indent=2))
    lines.append("contracts-json -->")

    return "\n".join(lines) + "\n"


def _parse_contracts_md(content: str) -> Optional[Dict[str, Any]]:
    """Extract the embedded JSON from contracts.md."""
    start = content.find("<!-- contracts-json")
    end = content.find("contracts-json -->")
    if start == -1 or end == -1:
        return None
    json_start = content.index("\n", start) + 1
    json_text = content[json_start:end].strip()
    try:
        return json.loads(json_text)
    except json.JSONDecodeError:
        return None


def get_contracts_text(skill_path: str) -> str:
    """Get a readable text representation of contracts for use in prompts."""
    contracts_path = _contracts_path(skill_path)
    if contracts_path.exists():
        content = contracts_path.read_text(encoding="utf-8")
        # Strip the embedded JSON block for prompt use
        end = content.find("<!-- contracts-json")
        if end != -1:
            return content[:end].strip()
        return content.strip()
    return ""


# ============================================================
# Layer 2: Test-case-level success criteria
# ============================================================

@dataclass
class SuccessCriteria:
    expected_artifacts: List[Dict[str, str]]
    success_description: str
    executable_checks: List[Dict[str, str]]
    failure_indicators: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_text(self) -> str:
        """Readable text for use in verification prompts."""
        parts = [f"Success: {self.success_description}\n"]
        if self.expected_artifacts:
            parts.append("Expected artifacts:")
            for a in self.expected_artifacts:
                parts.append(f"  - {a.get('description', '')} ({a.get('type', '')}) at {a.get('likely_path', 'unknown')}")
        if self.executable_checks:
            parts.append("Checks:")
            for c in self.executable_checks:
                parts.append(f"  - {c.get('description', '')}: {c.get('command', '')}")
        if self.failure_indicators:
            parts.append(f"Failure indicators: {self.failure_indicators}")
        return "\n".join(parts)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "SuccessCriteria":
        return SuccessCriteria(
            expected_artifacts=d.get("expected_artifacts", []),
            success_description=d.get("success_description", ""),
            executable_checks=d.get("executable_checks", []),
            failure_indicators=d.get("failure_indicators", []),
        )

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @staticmethod
    def load(path: str) -> "SuccessCriteria":
        with open(path, "r", encoding="utf-8") as f:
            return SuccessCriteria.from_dict(json.load(f))


def derive_success_criteria(
    skill_path: str,
    prompt: str,
    env_description: str,
) -> SuccessCriteria:
    """Derive test-case-specific success criteria."""
    skill_doc = _find_skill_doc(skill_path) or ""
    contracts_text = get_contracts_text(skill_path)

    messages = success_criteria_prompt(skill_doc, contracts_text, prompt, env_description)
    result = chat_completion_json(messages)

    criteria = SuccessCriteria.from_dict(result)
    print(f"  [criteria] {criteria.success_description[:100]}")
    print(f"  [criteria] {len(criteria.executable_checks)} checks, "
          f"{len(criteria.expected_artifacts)} expected artifacts")
    return criteria


# ============================================================
# Layer 3: Post-execution verification
# ============================================================

@dataclass
class CheckResult:
    description: str
    command: str
    passed: bool
    exit_code: int
    output: str


@dataclass
class VerificationResult:
    verdict: str              # "pass" | "fail" | "partial" | "inconclusive"
    confidence: float
    check_results: List[CheckResult]
    artifacts_produced: List[str]
    issues: List[str]
    summary: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "confidence": self.confidence,
            "check_results": [asdict(cr) for cr in self.check_results],
            "artifacts_produced": self.artifacts_produced,
            "issues": self.issues,
            "summary": self.summary,
        }

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)


def run_checks_in_container(
    checks: List[Dict[str, str]],
    container_name: str,
) -> List[CheckResult]:
    """Run executable checks inside a running Docker container.

    Uses `docker exec` to run each check command.
    """
    results = []
    for check in checks:
        cmd = check.get("command", "")
        desc = check.get("description", "")
        expected = check.get("expected_outcome", "exit code 0")

        if not cmd:
            continue

        try:
            proc = subprocess.run(
                ["docker", "exec", container_name, "bash", "-c", f"cd /workspace && {cmd}"],
                capture_output=True, text=True, timeout=60,
            )
            # Default: pass if exit code 0
            passed = proc.returncode == 0

            # Check for "output contains X" expected outcomes
            if "output contains" in expected.lower():
                search_text = expected.split("contains", 1)[1].strip().strip("'\"")
                passed = search_text in proc.stdout or search_text in proc.stderr

            results.append(CheckResult(
                description=desc,
                command=cmd,
                passed=passed,
                exit_code=proc.returncode,
                output=(proc.stdout + proc.stderr)[:1000],
            ))
            status = "PASS" if passed else "FAIL"
            print(f"    [{status}] {desc}")
        except subprocess.TimeoutExpired:
            results.append(CheckResult(
                description=desc, command=cmd, passed=False,
                exit_code=-1, output="TIMEOUT (60s)",
            ))
            print(f"    [TIMEOUT] {desc}")
        except Exception as e:
            results.append(CheckResult(
                description=desc, command=cmd, passed=False,
                exit_code=-1, output=str(e),
            ))
            print(f"    [ERROR] {desc}: {e}")

    return results


def run_checks_locally(
    checks: List[Dict[str, str]],
    working_dir: str,
) -> List[CheckResult]:
    """Run executable checks locally in a directory (for non-Docker verification)."""
    results = []
    for check in checks:
        cmd = check.get("command", "")
        desc = check.get("description", "")
        expected = check.get("expected_outcome", "exit code 0")

        if not cmd:
            continue

        try:
            proc = subprocess.run(
                ["bash", "-c", cmd],
                capture_output=True, text=True, timeout=60,
                cwd=working_dir,
            )
            passed = proc.returncode == 0
            if "output contains" in expected.lower():
                search_text = expected.split("contains", 1)[1].strip().strip("'\"")
                passed = search_text in proc.stdout or search_text in proc.stderr

            results.append(CheckResult(
                description=desc, command=cmd, passed=passed,
                exit_code=proc.returncode,
                output=(proc.stdout + proc.stderr)[:1000],
            ))
            status = "PASS" if passed else "FAIL"
            print(f"    [{status}] {desc}")
        except subprocess.TimeoutExpired:
            results.append(CheckResult(
                description=desc, command=cmd, passed=False,
                exit_code=-1, output="TIMEOUT (60s)",
            ))
        except Exception as e:
            results.append(CheckResult(
                description=desc, command=cmd, passed=False,
                exit_code=-1, output=str(e),
            ))

    return results


def judge_execution(
    criteria: SuccessCriteria,
    execution_effects: Dict[str, Any],
    check_results: List[CheckResult],
    agent_output: Optional[str] = None,
) -> VerificationResult:
    """LLM-based final judgment of execution success."""
    messages = verification_judgment_prompt(
        success_criteria=criteria.to_text(),
        execution_effects=execution_effects,
        check_results=[asdict(cr) for cr in check_results],
        agent_output=agent_output,
    )
    try:
        result = chat_completion_json(messages)
        return VerificationResult(
            verdict=result.get("verdict", "inconclusive"),
            confidence=result.get("confidence", 0.0),
            check_results=check_results,
            artifacts_produced=result.get("artifacts_produced", []),
            issues=result.get("issues", []),
            summary=result.get("summary", ""),
        )
    except Exception as e:
        print(f"  [judge] LLM call failed: {e}")
        # Fall back to check-based judgment
        all_passed = all(cr.passed for cr in check_results) if check_results else False
        return VerificationResult(
            verdict="pass" if all_passed else "inconclusive",
            confidence=0.5,
            check_results=check_results,
            artifacts_produced=[],
            issues=[f"LLM judgment failed: {e}"],
            summary="Fallback: based on check results only",
        )


def verify_execution(
    skill_path: str,
    prompt: str,
    env_description: str,
    execution_effects: Dict[str, Any],
    agent_output: Optional[str] = None,
    container_name: Optional[str] = None,
    working_dir: Optional[str] = None,
    criteria: Optional[SuccessCriteria] = None,
) -> VerificationResult:
    """Full verification pipeline: derive criteria → run checks → judge.

    Provide either container_name (for Docker checks) or working_dir (for local checks).
    If neither, only LLM judgment is performed (no executable checks).
    """
    # Ensure contracts exist
    load_or_derive_contracts(skill_path)

    # Derive criteria if not provided
    if criteria is None:
        criteria = derive_success_criteria(skill_path, prompt, env_description)

    # Run executable checks
    check_results = []
    if container_name:
        check_results = run_checks_in_container(criteria.executable_checks, container_name)
    elif working_dir:
        check_results = run_checks_locally(criteria.executable_checks, working_dir)

    # LLM judgment
    result = judge_execution(criteria, execution_effects, check_results, agent_output)

    print(f"  [verdict] {result.verdict} (confidence={result.confidence:.2f}): {result.summary}")
    return result


# ============================================================
# CLI
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Execution verification for SkillProbe")
    sub = parser.add_subparsers(dest="command")

    # derive-contracts
    p_contracts = sub.add_parser("derive-contracts", help="Derive contracts for a skill")
    p_contracts.add_argument("--skill", required=True, help="Path to skill directory")

    # derive-criteria
    p_criteria = sub.add_parser("derive-criteria", help="Derive success criteria for a test case")
    p_criteria.add_argument("--skill", required=True)
    p_criteria.add_argument("--prompt", required=True)
    p_criteria.add_argument("--env-description", required=True)
    p_criteria.add_argument("--out", help="Output path for criteria JSON")

    # verify
    p_verify = sub.add_parser("verify", help="Verify an execution")
    p_verify.add_argument("--skill", required=True)
    p_verify.add_argument("--prompt", required=True)
    p_verify.add_argument("--env-description", required=True)
    p_verify.add_argument("--criteria", help="Path to pre-derived criteria JSON")
    p_verify.add_argument("--run-dir", help="Path to execution output directory")
    p_verify.add_argument("--working-dir", help="Working directory for local checks")
    p_verify.add_argument("--out", help="Output path for verification result JSON")

    args = parser.parse_args()

    if args.command == "derive-contracts":
        contracts = load_or_derive_contracts(args.skill)
        if contracts:
            print(f"\nContracts derived:")
            print(f"  Artifact types: {contracts.get('artifact_types', [])}")
            print(f"  Invariants: {len(contracts.get('invariants', []))}")
            print(f"  Generic checks: {len(contracts.get('generic_checks', []))}")
        else:
            print("Failed to derive contracts")

    elif args.command == "derive-criteria":
        criteria = derive_success_criteria(args.skill, args.prompt, args.env_description)
        print(f"\nSuccess criteria:")
        print(f"  {criteria.success_description}")
        print(f"  Expected artifacts: {len(criteria.expected_artifacts)}")
        print(f"  Checks: {len(criteria.executable_checks)}")
        if args.out:
            criteria.save(args.out)
            print(f"  Saved to {args.out}")

    elif args.command == "verify":
        # Load effects from run directory
        effects = {}
        if args.run_dir:
            # Look for enriched steps to extract effects
            steps_path = Path(args.run_dir)
            for p in steps_path.rglob("raw.enriched.steps.json"):
                with open(p, "r", encoding="utf-8") as f:
                    steps = json.load(f)
                # Aggregate effects from all steps
                for step in steps:
                    step_effects = step.get("effects", {})
                    for key in ["filesAdded", "filesRemoved", "filesModified"]:
                        effects.setdefault(key, []).extend(step_effects.get(key, []))
                    counts = effects.setdefault("counts", {"added": 0, "removed": 0, "modified": 0})
                    step_counts = step_effects.get("counts", {})
                    counts["added"] += step_counts.get("added", 0)
                    counts["removed"] += step_counts.get("removed", 0)
                    counts["modified"] += step_counts.get("modified", 0)
                    if step_effects.get("gitChanged"):
                        effects["gitChanged"] = True
                break

        # Load criteria
        criteria = None
        if args.criteria:
            criteria = SuccessCriteria.load(args.criteria)

        result = verify_execution(
            skill_path=args.skill,
            prompt=args.prompt,
            env_description=args.env_description,
            execution_effects=effects,
            working_dir=args.working_dir or args.run_dir,
            criteria=criteria,
        )

        print(f"\nVerdict: {result.verdict} ({result.confidence:.0%} confidence)")
        print(f"Summary: {result.summary}")
        if result.issues:
            print("Issues:")
            for issue in result.issues:
                print(f"  - {issue}")

        if args.out:
            result.save(args.out)
            print(f"Saved to {args.out}")

    else:
        parser.print_help()
