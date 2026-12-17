import importlib.util
import json
from pathlib import Path

SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "scripts"
    / "audit_lexical_examples.py"
)
SPEC = importlib.util.spec_from_file_location("audit_lexical_examples", SCRIPT_PATH)
if SPEC is None or SPEC.loader is None:
    raise ImportError(f"Cannot load audit script from {SCRIPT_PATH}")
AUDIT_MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT_MODULE)
audit_examples = AUDIT_MODULE.audit_examples


undefined