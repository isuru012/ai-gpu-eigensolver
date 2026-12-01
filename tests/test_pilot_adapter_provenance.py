from copy import deepcopy
import hashlib
from pathlib import Path

import pytest

from ai_lobpcg.pilot_adapter import verify as provenance


def test_registered_adapter_is_exactly_the_reviewed_sandbox_change():
    folder = Path(provenance.__file__).parent
    link = provenance.read_json(folder / "provenance.json")
    original = (folder.parent / "propose.py").read_bytes()
    corrected = (folder / "propose.py").read_bytes()
    assert corrected.replace(b',"-c",\'windows.sandbox="unelevated"\'', b"") == original
    assert hashlib.sha256(original).hexdigest() == link["original_adapter_sha256"]
    assert hashlib.sha256(corrected).hexdigest() == link["corrected_adapter_sha256"]


@pytest.mark.parametrize("component", ["solver", "runtime", "validator", "protocol"])
def test_other_identity_changes_fail(component):
    identity = {"sources": {"solver": "solver", "validator": "validator"},
                "protected_runtime_sha256": "runtime", "protocol": {"seeds": [71]}}
    provenance.require_identity(identity, deepcopy(identity))
    altered = deepcopy(identity)
    if component in altered["sources"]:
        altered["sources"][component] = "changed"
    elif component == "runtime":
        altered["protected_runtime_sha256"] = "changed"
    else:
        altered["protocol"]["seeds"] = [72]
    with pytest.raises(ValueError, match="Baseline identity differs"):
        provenance.require_identity(identity, altered)
