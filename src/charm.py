# Copyright 2025
# License-Identifier: Apache-2.0
from __future__ import annotations
import logging
from typing import Any, Dict, Optional, MutableMapping, List

from ops.charm import CharmBase
from ops.main import main
from ops.model import ActiveStatus, BlockedStatus, Relation, StatusBase

from charms.validation_helpers import validate_config
from config_schema import make_schema

logger = logging.getLogger(__name__)

PEER_REL = "cluster"
KEY = "cluster-name"

class ConfigValidateCharm(CharmBase):
    def __init__(self, *args):
        super().__init__(*args)
        self.framework.observe(self.on.install, self._on_install)
        self.framework.observe(self.on.leader_elected, self._on_leader_elected)
        self.framework.observe(self.on.config_changed, self._on_config_changed)
        self.framework.observe(self.on.update_status, self._on_update_status)

    def _on_install(self, _) -> None:
        self.unit.status = ActiveStatus("installed")

    def _on_leader_elected(self, _) -> None:
        self._refresh_status()

    def _on_config_changed(self, _) -> None:
        self._refresh_status()

    def _on_update_status(self, _) -> None:
        self._refresh_status()

    def _peer_rel(self) -> Optional[Relation]:
        """Return the cluster peer relation (None very early in lifecycle)."""
        return self.model.get_relation(PEER_REL)

    def _app_peer_data(self) -> Optional[MutableMapping[str, str]]:
        """Application databag (leader-writable, all-units readable)."""
        rel = self._peer_rel()
        if not rel:
            return None
        return rel.data[self.app]

    def _get_prev_cluster_name(self) -> str:
        """Read previously stored cluster-name from app databag (or empty)."""
        bag = self._app_peer_data()
        if not bag:
            return ""
        return (bag.get("cluster-name") or "").strip()

    def _persist_cluster_name_once(self, value: str) -> None:
        if not self.unit.is_leader():
            return
        rel = self.model.get_relation(PEER_REL)
        if not rel:
            return
        bag = rel.data[self.app]
        prev = (bag.get(KEY) or "").strip()
        cur = (value or "").strip()
        if not cur:
            return
        if prev:
            if prev != cur:
                logger.info("cluster-name already set to %r; ignoring new %r", prev, cur)
            return
        bag[KEY] = cur
        logger.info("Persisted cluster-name=%r to peer app databag", cur)

    def _refresh_status(self) -> None:
        cfg: Dict[str, Any] = dict(self.config)

        prev = self._get_prev_cluster_name()
        model, errors = validate_config(make_schema(prev), cfg)

        if errors:
            status = self._status_from_errors(errors, max_errors=5, max_warnings=3)
            logger.warning("Config errors: %s", [getattr(e, "__dict__", str(e)) for e in errors])
            self.unit.status = status
            return

        current = (model.model_dump(by_alias=True).get("cluster-name") or "").strip()
        self._persist_cluster_name_once(current)
        logger.info("Persisted cluster-name=%r to peer app databag", current)

        self.unit.status = ActiveStatus("config ok")

    def _status_from_errors(
            self,
            errors: List[Any],
            *,
            max_errors: int = 5,
            max_warnings: int = 3,
    ) -> StatusBase:
        """Render detailed error messages into a concise status string.

        Each line looks like: "[missing] bucket: bucket is required when storage-class is provided"
        """
        err_lines: List[str] = []
        warn_lines: List[str] = []

        for e in errors:
            field = getattr(e, "field", None) or "<config>"
            code = getattr(e, "code", "invalid")
            msg = getattr(e, "message", "invalid value")
            severity = getattr(e, "severity", "error")
            line = f"[{code}] {field}: {msg}"
            if severity == "warning":
                warn_lines.append(line)
            else:
                err_lines.append(line)

        def dedup(seq: List[str]) -> List[str]:
            seen = set()
            out: List[str] = []
            for s in seq:
                if s not in seen:
                    seen.add(s)
                    out.append(s)
            return out

        err_lines = dedup(err_lines)
        warn_lines = dedup(warn_lines)

        parts: List[str] = []
        if err_lines:
            parts.append("errors: " + self._summarize_lines(err_lines, max_errors))
        if warn_lines:
            parts.append("warnings: " + self._summarize_lines(warn_lines, max_warnings))

        return BlockedStatus("; ".join(parts) or "configuration invalid")

    @staticmethod
    def _summarize_lines(lines: List[str], limit: int) -> str:
        """Join up to `limit` lines with and append '+N more' if truncated."""
        if len(lines) <= limit:
            return "; ".join(lines)
        shown = "; ".join(lines[:limit])
        remaining = len(lines) - limit
        return f"{shown}; +{remaining} more"


if __name__ == "__main__":
    main(ConfigValidateCharm)
