"""Test-only governance capability helpers.

This module is intentionally under ``tests`` and is not part of the installed
IndustrialGuard package. Production callers must obtain capabilities through
``authorize_execution`` using an approved manifest, policy, and evidence set.
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path
from types import MappingProxyType

from industrialguard.data.governance_enforcement import (
    POLICY_VERSION,
    ExecutionAuthorization,
    _AUTHORITY,
)


def issue_synthetic_test_authorization(
    dataset_id: str = "synthetic-fixture",
) -> ExecutionAuthorization:
    """Issue a fixture-only authorization for tests of synthetic tensors."""
    if not dataset_id.startswith("synthetic-"):
        raise ValueError(
            "Synthetic test authorization requires a synthetic-* identifier"
        )
    instance = object.__new__(ExecutionAuthorization)
    object.__setattr__(instance, "dataset_id", dataset_id)
    object.__setattr__(instance, "dataset_version", "fixture")
    object.__setattr__(instance, "categories", ())
    object.__setattr__(instance, "usage", "synthetic_test")
    object.__setattr__(instance, "manifest_fingerprint", "")
    object.__setattr__(instance, "split_fingerprint", "")
    object.__setattr__(instance, "policy_fingerprint", "")
    object.__setattr__(instance, "policy_version", POLICY_VERSION)
    object.__setattr__(instance, "issued_at_ns", time.time_ns())
    object.__setattr__(instance, "decision_id", "synthetic-test-only")
    object.__setattr__(instance, "_authority", _AUTHORITY)
    object.__setattr__(
        instance,
        "_manifest_path",
        Path(tempfile.gettempdir()) / "synthetic-no-manifest",
    )
    object.__setattr__(
        instance,
        "_registry_path",
        Path(tempfile.gettempdir()) / "synthetic-no-registry",
    )
    object.__setattr__(instance, "_evidence_root", Path(tempfile.gettempdir()))
    object.__setattr__(instance, "_manifest_snapshot", "")
    object.__setattr__(instance, "_registry_snapshot", "")
    object.__setattr__(instance, "_manifest", MappingProxyType({}))
    object.__setattr__(instance, "_registry", MappingProxyType({}))
    object.__setattr__(instance, "_file_stat_snapshot", MappingProxyType({}))
    object.__setattr__(instance, "_trust_root_registry_path", None)
    object.__setattr__(instance, "_trust_root_registry_sha256", None)
    object.__setattr__(
        instance,
        "_decision_trace",
        MappingProxyType(
            {"decision_id": "synthetic-test-only", "decision": "TEST_ONLY"}
        ),
    )
    return instance
