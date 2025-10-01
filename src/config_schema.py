# Copyright 2025
# License-Identifier: Apache-2.0
from __future__ import annotations

"""
Concrete validation schema for the charm's config.yaml.

Params:
- bucket / credentials / storage-class / path / region / bucket-region/ cluster-name / profile / debug

Rules:

- profile in  {"production","testing"} (lowercased)
- debug cannot be true when profile == "production"
- region and bucket-region equality when both provided
- if path or storage-class is provided bucket is mandatory
- cluster-name can be set only once 

Validation:

- bucket: (3–63, lowercase/digits/-/.)
- credentials: only secret:ID
- storage-class: ENUM
- path: (≤1024 bytes, no leading /)
- region: string, (3-63 char, lowercase/digits/-/.)
- bucket-region: string, (3-63 char, lowercase/digits/-/.)
- cluster-name: string
- profile: ENUM
"""

from enum import StrEnum
from typing import Any, Dict, Optional

from charms.validation_helpers import (
    ConfigSchema, FieldSpec, CrossRule, When, Op,
)

# ---------------- Enums ----------------

class StorageClass(StrEnum):
    STANDARD = "STANDARD"
    NEARLINE = "NEARLINE"
    COLDLINE = "COLDLINE"
    ARCHIVE = "ARCHIVE"


class Profile(StrEnum):
    PRODUCTION = "production"
    TESTING = "testing"


# -------------- Regexes -------------

# 3–63 chars, lowercase letters/digits/.-, begin/end with alnum
_NAME_RX = r"^[a-z0-9](?:[a-z0-9.-]{1,61})[a-z0-9]$"
# credentials must look like "secret:ID"
_CRED_RX = r"^secret:[A-Za-z0-9._:/\-]+$"


# ---------------- Custom checks ----------------

def _check_path_no_leading_slash(values: Dict[str, Any]) -> str | None:
    """Return an error message if 'path' starts with /."""
    p = (values.get("path") or "").strip()
    if p.startswith("/"):
        return "path must not start with '/'"
    return None


def _conflict_debug_with_production(values: Dict[str, Any]) -> str | None:
    """Forbid debug=true when profile=production (accept enum or str)."""
    profile = values.get("profile")
    prof = profile.value if isinstance(profile, Profile) else str(profile or "").strip().lower()
    if prof == Profile.PRODUCTION.value and values.get("debug") is True:
        return "debug cannot be true when profile=production"
    return None


def _cluster_name_immutable(previous: Optional[str]) -> CrossRule:
    """Return a custom rule enforcing 'cluster-name' can be set only once.

    Pass the previously stored value (from a peer app databag). If None/empty,
    initial set is allowed; subsequent changes are blocked.
    """
    prev = (previous or "").strip()

    def _check(values: Dict[str, Any]) -> str | None:
        current = (values.get("cluster-name") or "").strip()
        if not prev:
            return None
        if current and current != prev:
            return f"cluster-name is immutable (was {prev}, now {current})"
        return None

    return CrossRule(kind="custom", fields=("cluster-name",), check=_check, code="conflict")


# ---------------- Schema factory ----------------

def make_schema(previous_cluster_name: Optional[str] = None) -> ConfigSchema:
    """Create a schema; optionally enforce immutability of cluster-name.

    Args:
        previous_cluster_name: the previously persisted cluster-name. When provided
        and non-empty, any change will be rejected by a custom rule.
    """
    fields = [
        FieldSpec(
            name="bucket",
            typ=str,
            required=False,
            alias="bucket",
            description="Optional storage bucket (3–63, lowercase/digits/-/.)",
            regex=_NAME_RX,
            normalizers=("strip",),
        ),
        FieldSpec(
            name="credentials",
            typ=str,
            required=True,
            alias="credentials",
            description="Juju secret ID (NOT the plaintext content)",
            normalizers=("strip",),
            regex=_CRED_RX,
            secret_ref=True,
        ),
        FieldSpec(
            name="storage_class",
            typ=StorageClass,
            required=False,
            alias="storage-class",
            description="Optional STANDARD|NEARLINE|COLDLINE|ARCHIVE",
            normalizers=("strip", "upper"),
        ),
        FieldSpec(
            name="path",
            typ=str,
            required=False,
            alias="path",
            description="Optional object prefix (≤1024B, no leading /)",
            normalizers=("strip",),
            max_len=1024,
        ),
        FieldSpec(
            name="region",
            typ=str,
            required=False,
            alias="region",
            description="Optional region; must match bucket-region if both set",
            normalizers=("strip",),
            regex=_NAME_RX,
        ),
        FieldSpec(
            name="bucket_region",
            typ=str,
            required=False,
            alias="bucket-region",
            description="Optional region for the bucket; must equal region if both set",
            normalizers=("strip",),
            regex=_NAME_RX,
        ),
        FieldSpec(
            name="cluster_name",
            typ=str,
            required=False,
            alias="cluster-name",
            default="",
            description="The name of the cluster. This can only be set once.",
            normalizers=("strip",),
        ),
        FieldSpec(
            name="profile",
            typ=Profile,
            required=False,
            alias="profile",
            default=Profile.TESTING,
            description='Profile: "production" or "testing".',
            normalizers=("strip", "lower"),
        ),
        FieldSpec(
            name="debug",
            typ=bool,
            required=False,
            alias="debug",
            default=False,
            description="Enable debug mode (forbids production profile)",
        ),
    ]

    rules = [
        # If storage-class or path is set, bucket must be set
        CrossRule(
            kind="implies",
            pairs=(("storage-class", "bucket"), ("path", "bucket")),
            message="bucket is required when storage-class or path is provided",
            code="missing",
        ),
        # If both regions are set, they must match
        CrossRule(
            kind="equals",
            fields=("region", "bucket-region"),
            message="region and bucket-region must be identical",
            code="invalid",
        ),
        # path must NOT start with /
        CrossRule(
            kind="custom",
            fields=("path",),
            check=_check_path_no_leading_slash,
            code="invalid",
        ),
        # debug cannot be true when profile=production
        CrossRule(
            kind="custom",
            check=_conflict_debug_with_production,
            code="conflict",
        ),
    ]

    if (previous_cluster_name or "").strip():
        rules.append(_cluster_name_immutable(previous_cluster_name))

    return ConfigSchema(fields=fields, rules=rules, extra="ignore")


schema: ConfigSchema = make_schema()
