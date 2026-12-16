from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest


MAKEFILE = Path("Makefile")


def _makefile() -> str:
    return MAKEFILE.read_text(encoding="utf-8")


def _target_block(name: str) -> str:
    text = _makefile()
    marker = f"{name}:"
    start = text.index(marker)
    next_target = len(text)
    for line_start in range(start + len(marker), len(text)):
        if text[line_start - 1] != "\n":
            continue
        line = text[line_start : text.find("\n", line_start)]
        if line and not line.startswith("\t") and line[0].isalnum() and ":" in line:
            next_target = line_start
            break
    return text[start:next_target]


def _prerequisites(name: str) -> str:
    """The target's own line: what it depends on, not its recipe or comments."""
    return _target_block(name).splitlines()[0]


def test_existing_dev_targets_are_preserved():
    text = _makefile()

    for target in ("dev", "dev-real", "dev-ollama"):
        assert f"{target}:" in text

    # dev is the internal smoke path - must remain deterministic/scripted
    dev_block = _target_block("dev")
    assert "MOCK_LLM=true" in dev_block
    assert "DEMO_ROUTER=true" in dev_block
    assert "env LLM_PROVIDER=ollama MOCK_LLM=false" in _target_block("dev-ollama")


def test_demo_target_exists_and_uses_remote_llm():
    block = _target_block("demo")

    assert "LLM_PROVIDER=remote" in block
    assert "LLM_PROMPT_PROFILE=demo" in block
    assert "MOCK_LLM=false" in block


def test_demo_target_requires_env_validation():
    block = _target_block("demo")

    # Must check that .env file exists before starting
    assert "test -f .env" in block
    # Must validate all three required remote-provider fields
    assert "LLM_BASE_URL" in block
    assert "LLM_API_KEY" in block
    assert "LLM_MODEL" in block
    # Validation must happen before install
    assert block.index("test -f .env") < block.index("$(MAKE) install")


def test_demo_target_does_not_use_demo_router():
    block = _target_block("demo")

    assert "DEMO_ROUTER=true" not in block


def test_demo_target_enables_rag_with_seed_path():
    block = _target_block("demo")

    assert "MOCK_RAG=true" not in block
    assert "RAG_SEED_PATH=" in block
    assert ".chroma-demo/" in block


def test_demo_local_target_scripts_steps_and_lets_ollama_word_replies():
    # An 8B local model stalled when it drove the whole call, so demo-local
    # runs the scripted router and uses the model only for the replies'
    # wording and for answers from the demo practice facts.
    block = _target_block("demo-local")

    assert "DEMO_ROUTER=true" in block
    assert "NATURAL_REPLIES=$(NATURAL_REPLIES)" in block
    assert "NATURAL_REPLIES ?= true" in _makefile()
    assert "LLM_PROVIDER=ollama" in block
    assert "RAG_SEED_PATH='data/rag_seed/demo_practice'" in block


def test_demo_local_tries_the_neural_voice_but_starts_without_it():
    # As a prerequisite, a failed voice download would stop the whole demo.
    assert "install-voice" not in _prerequisites("demo-local")
    assert "install-voice || {" in _target_block("demo-local")


@pytest.mark.parametrize("target", ["demo-local", "dev-ollama"])
def test_ollama_settings_are_left_to_the_app(target):
    # Injecting Makefile defaults would override what .env says.
    block = _target_block(target)
    assert "OLLAMA_MODEL" not in block and "OLLAMA_BASE_URL" not in block


def test_bare_make_still_runs_the_demo():
    targets = re.findall(r"^([A-Za-z][\w-]*):(?!=)", _makefile(), re.MULTILINE)
    assert targets[0] == "demo"


@pytest.mark.parametrize(
    "version, ok",
    [("20.18.0", False), ("20.19.0", True), ("21.7.3", False), ("22.11.0", False),
     ("22.12.0", True), ("24.1.0", True)],
)
def test_node_check_matches_what_vite_supports(version, ok):
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    script = Path("scripts/check-node.js").read_text(encoding="utf-8")
    fake = f"Object.defineProperty(process, 'versions', {{ value: {{ node: '{version}' }} }});\n"
    assert (subprocess.run([node, "-e", fake + script]).returncode == 0) is ok


def test_voice_downloads_are_checksum_verified():
    text = _makefile()
    for name in ("kokoro-v1.0.int8.onnx", "kokoro-v1.0.onnx", "voices-v1.0.bin"):
        assert re.search(rf"^SHA256_{re.escape(name)} := [0-9a-f]{{64}}$", text, re.MULTILINE)
    assert "shasum -a 256 -c" in text


def test_demo_local_target_does_not_require_env():
    block = _target_block("demo-local")

    # demo-local must not gate on .env - it must work without any API key
    assert "test -f .env" not in block
    assert "LLM_API_KEY" not in block


def test_demo_target_forces_policy_profile_demo():
    """C4.3: demo target must force POLICY_PROFILE=demo so consent gates are skipped."""
    block = _target_block("demo")
    assert "POLICY_PROFILE=demo" in block


def test_demo_local_target_forces_policy_profile_demo():
    """C4.3: demo-local must also force POLICY_PROFILE=demo (same product intent)."""
    block = _target_block("demo-local")
    assert "POLICY_PROFILE=demo" in block


def test_readme_quickstart_leads_with_make_demo():
    readme = Path("README.md").read_text(encoding="utf-8")
    quickstart_start = readme.index("## Quickstart")
    next_section = readme.index("\n## ", quickstart_start + 1)
    quickstart = readme[quickstart_start:next_section]

    assert "make demo" in quickstart
    # make dev must not appear as a bare command in the quickstart
    assert not re.search(r"^\s*make dev\s*$", quickstart, re.MULTILINE)


def test_readme_does_not_recommend_paid_providers_as_primary():
    readme = Path("README.md").read_text(encoding="utf-8")
    quickstart_start = readme.index("## Quickstart")
    next_section = readme.index("\n## ", quickstart_start + 1)
    quickstart = readme[quickstart_start:next_section].lower()

    # Paid-only providers must not appear as recommended primary path
    for term in ("openai.com/v1", "billing-required"):
        assert term not in quickstart, f"Forbidden paid-provider reference in Quickstart: {term}"


def test_public_makefile_and_readme_do_not_use_recruiter_wording():
    public_text = _makefile() + "\n" + Path("README.md").read_text(encoding="utf-8")

    assert "recruiter" not in public_text.lower()


# ── Environment contract ──────────────────────────────────────────────────────
# The system python3 drifts (Homebrew moved it to 3.15, which chromadb's
# onnxruntime has no wheels for), so every Python command must go through the
# project virtualenv pinned to 3.13.


def test_install_uses_project_venv_not_system_pip():
    text = _makefile()

    assert "--break-system-packages" not in text
    assert "pip3 install" not in text
    assert "PYTHON ?= python3.13" in text
    assert "$(PY) -m pip install" in text


def test_test_target_runs_pytest_from_venv():
    block = _target_block("test")

    assert "$(PY) -m pytest" in block
    assert "python3 -m pytest" not in block


@pytest.mark.parametrize("target", ["demo", "demo-local", "dev", "dev-real", "dev-ollama"])
def test_run_targets_use_supervised_launcher(target):
    block = _target_block(target)

    # The launcher waits for the backend and stops it on exit; a bare
    # `uvicorn ... &` leaves an orphaned server holding :8000.
    assert "$(RUN_STACK)" in block
    assert "uvicorn" not in block


def test_ollama_targets_let_the_launcher_manage_ollama():
    # demo-local must always come up: without Ollama it runs with the scripted
    # wording. dev-ollama is pointless without the model, so it stops.
    assert "OLLAMA=optional" in _target_block("demo-local")
    assert "OLLAMA=required" in _target_block("dev-ollama")
    for target in ("demo", "dev", "dev-real"):
        assert "OLLAMA=" not in _target_block(target)


def test_launcher_is_valid_shell():
    script = Path(__file__).resolve().parents[1] / "scripts" / "run-stack.sh"
    result = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("target", ["demo", "dev-real", "test"])
def test_rag_targets_install_rag_extra(target):
    # These run real RAG (or the full test suite, which exercises ChromaDB).
    assert "install-rag" in _target_block(target)


@pytest.mark.parametrize("target", ["dev", "dev-ollama", "demo-local"])
def test_scripted_targets_skip_rag_extra(target):
    # MOCK_RAG=true paths stay on the quick install (no torch download).
    assert "MOCK_RAG=true" in _makefile()
    assert "install-rag" not in _prerequisites(target)
