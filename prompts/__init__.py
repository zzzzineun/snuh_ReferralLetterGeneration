"""Prompt store: stage1/, stage2/ and single_stage/ hold prompt text files (stage1.txt, stage2_guided.txt, ...); stage1/ and stage2/ also have system.txt.
Adding a prompt only needs a new file; the file name is its key. Usage: PROMPT["stage2"]["stage2_guided"], SYSTEM_PROMPT["stage2"] ({input} marks the placeholder).
Gemma-2 chat templates have no system role, so callers prepend the system text to the user turn (see run.py build_prompt)."""
import os

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROMPT, SYSTEM_PROMPT = {}, {}


def _read(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


for _stage in ["stage1", "stage2", "single_stage"]:
    _dir = os.path.join(_BASE_DIR, _stage)
    PROMPT[_stage] = {f[:-4]: _read(os.path.join(_dir, f)) for f in sorted(os.listdir(_dir)) if f.endswith(".txt") and f != "system.txt"}
    if os.path.exists(os.path.join(_dir, "system.txt")):
        SYSTEM_PROMPT[_stage] = _read(os.path.join(_dir, "system.txt")).strip()
