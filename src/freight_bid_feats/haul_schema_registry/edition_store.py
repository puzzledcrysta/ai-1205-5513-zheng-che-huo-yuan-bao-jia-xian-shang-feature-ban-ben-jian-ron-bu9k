"""SQLite WAL edition persistence with half-open window overlap checks and CAS locking."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from freight_bid_feats.core.freight_store import (
    FreightDomainError,
    FreightSqliteStorage,
    write_json_atomic,
)
from freight_bid_feats.haul_schema_registry.contracts import (
    FeatureSchemaEdition,
    SchemaCursor,
    SchemaPublishRequest,
    SchemaWindow,
    format_utc_timestamp,
    parse_utc_timestamp,
)


def _utc_now_iso() -> str:
    return format_utc_timestamp(datetime.now(timezone.utc))


class SchemaEditionRepository:
    """Persistent registry enforcing  half-open windows and  optimistic locking."""

    def __init__(self, storage: FreightSqliteStorage, snapshot_path: str | Path | None = None) -> None:
        self._storage = storage
        self._snapshot_path = Path(snapshot_path) if snapshot_path else None

    def _row_to_edition(self, row: object) -> FeatureSchemaEdition:
        spec = json.loads(row["spec_json"])  # type: ignore[index]
        return FeatureSchemaEdition(
            edition_id=str(row["edition_id"]),  # type: ignore[index]
            revision_num=int(row["revision_num"]),  # type: ignore[index]
            window=SchemaWindow(
                valid_from_utc=str(row["valid_from_utc"]),  # type: ignore[index]
                valid_until_utc=str(row["valid_until_utc"]),  # type: ignore[index]
            ),
            corridor_bins=tuple(float(v) for v in spec["corridor_bins"]),
            tonnage_scale=float(spec["tonnage_scale"]),
            toll_multiplier=float(spec["toll_multiplier"]),
            ood_z_threshold=float(spec["ood_z_threshold"]),
            feature_names=tuple(str(v) for v in spec["feature_names"]),
            config_hash=str(row["config_hash"]),  # type: ignore[index]
            updated_at_utc=str(row["updated_at_utc"]),  # type: ignore[index]
            is_active=bool(int(row["is_active"])),  # type: ignore[index]
        )

    def _validate_bins(self, bins: tuple[float, ...]) -> None:
        if len(bins) < 2:
            raise FreightDomainError("INVALID_BINS", "corridor_bins must contain at least 2 boundaries")
        for idx in range(1, len(bins)):
            if bins[idx] <= bins[idx - 1]:
                raise FreightDomainError("INVALID_BINS", f"corridor_bins must be strictly increasing: {bins}")

    def list_all(self) -> list[FeatureSchemaEdition]:
        with self._storage.read_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM schema_editions ORDER BY revision_num ASC, valid_from_utc ASC"
            ).fetchall()
        return [self._row_to_edition(row) for row in rows]

    def get_cursor(self) -> SchemaCursor | None:
        with self._storage.read_conn() as conn:
            row = conn.execute("SELECT * FROM schema_cursor WHERE singleton_id = 1").fetchone()
        if row is None:
            return None
        return SchemaCursor(
            active_edition_id=str(row["active_edition_id"]),
            revision_num=int(row["revision_num"]),
            config_hash=str(row["config_hash"]),
            updated_at_utc=str(row["updated_at_utc"]),
        )

    def get_active_edition(self) -> FeatureSchemaEdition:
        cursor = self.get_cursor()
        if cursor is None:
            raise FreightDomainError("NO_ACTIVE_SCHEMA", "No schema edition has been published yet")
        with self._storage.read_conn() as conn:
            row = conn.execute(
                "SELECT * FROM schema_editions WHERE edition_id = ?",
                (cursor.active_edition_id,),
            ).fetchone()
        if row is None:
            raise FreightDomainError("NO_ACTIVE_SCHEMA", f"Cursor references missing edition: {cursor.active_edition_id}")
        return self._row_to_edition(row)

    def _active_editions(self) -> list[FeatureSchemaEdition]:
        return [ed for ed in self.list_all() if ed.is_active]

    def find_edition_for_instant(self, instant_utc: str) -> FeatureSchemaEdition:
        """Select the unique active edition whose half-open UTC window [from, until) contains instant_utc."""
        target_iso = format_utc_timestamp(parse_utc_timestamp(instant_utc))
        matches = [
            ed for ed in self.list_all()
            if ed.is_active and ed.window.contains(target_iso)
        ]
        if not matches:
            raise FreightDomainError(
                "SCHEMA_WINDOW_MISS",
                f"No active schema edition covers UTC instant {target_iso}",
                {"instant_utc": target_iso},
            )
        if len(matches) > 1:
            raise FreightDomainError(
                "SCHEMA_WINDOW_AMBIGUOUS",
                f"Multiple schema editions overlap at {target_iso}",
                {"editions": [m.edition_id for m in matches]},
            )
        return matches[0]

    def resolve_routing_edition(self, instant_utc: str) -> tuple[FeatureSchemaEdition, str]:
        """Adjudicate the mixed-window routing boundary for a single instant.

        Returns the edition that governs the instant plus a machine-readable routing reason.
        Policy (deterministic, independent of batch neighbours):

        - ``WINDOW_MATCH``: exactly one active half-open window contains the instant.
        - ``OVERLAP_RESOLVED_NEWEST_WINDOW``: defensively resolves legacy/ambiguous overlap by
          choosing the active edition with the latest ``valid_from_utc`` (then revision/edition id).
          New publications deactivate replaced versions, so this is only a corruption guard.
        - ``GAP_BEFORE_EARLIEST_CLAMPED``: instant predates every active window -> earliest window.
        - ``GAP_BRIDGED_TO_PRIOR_WINDOW``: interior gap -> most recent window that already started
          (keeps lagging waybills on their preceding rule window).
        - ``GAP_BRIDGED_TO_NEXT_WINDOW``: no preceding window -> earliest window.

        Keeping the instant -> edition mapping per sample (instead of forcing the whole batch onto
        the current edition) prevents lagging waybills from being charged a newer holiday toll
        multiplier, while still exposing each sample's resolved rule window to downstream.
        """
        target_iso = format_utc_timestamp(parse_utc_timestamp(instant_utc))
        point = parse_utc_timestamp(target_iso)
        active = self._active_editions()
        if not active:
            raise FreightDomainError("NO_ACTIVE_SCHEMA", "No active schema edition is available for routing")

        matches = [ed for ed in active if ed.window.contains(target_iso)]
        if len(matches) == 1:
            return matches[0], "WINDOW_MATCH"
        if len(matches) > 1:
            chosen = max(
                matches,
                key=lambda ed: (ed.window.start_dt(), ed.revision_num, ed.edition_id),
            )
            return chosen, "OVERLAP_RESOLVED_NEWEST_WINDOW"

        earliest = min(active, key=lambda ed: (ed.window.start_dt(), ed.edition_id))
        if point < earliest.window.start_dt():
            return earliest, "GAP_BEFORE_EARLIEST_CLAMPED"
        preceding = [ed for ed in active if ed.window.start_dt() <= point]
        if preceding:
            chosen = max(
                preceding,
                key=lambda ed: (ed.window.start_dt(), ed.revision_num, ed.edition_id),
            )
            return chosen, "GAP_BRIDGED_TO_PRIOR_WINDOW"
        return earliest, "GAP_BRIDGED_TO_NEXT_WINDOW"

    def publish_with_cas(self, req: SchemaPublishRequest) -> tuple[FeatureSchemaEdition, list[str]]:
        """Publish new or updated schema edition enforcing  half-open overlap &  CAS lock.

        Any previously active edition whose half-open window intersects the newly published
        window is a replaced version and is deactivated in the same transaction, so a single
        UTC instant can never resolve to two live rule versions. Non-overlapping historical
        windows stay active for point-in-time replay of lagging waybills.
        """
        self._validate_bins(req.corridor_bins)
        norm_from = format_utc_timestamp(parse_utc_timestamp(req.valid_from_utc))
        norm_until = format_utc_timestamp(parse_utc_timestamp(req.valid_until_utc))
        candidate_window = SchemaWindow(valid_from_utc=norm_from, valid_until_utc=norm_until)
        config_hash = req.compute_config_hash()
        now_iso = _utc_now_iso()
        overlap_conflicts: list[str] = []
        retired_editions: list[str] = []

        with self._storage.write_tx() as conn:
            cursor_row = conn.execute("SELECT * FROM schema_cursor WHERE singleton_id = 1").fetchone()
            current_rev = int(cursor_row["revision_num"]) if cursor_row is not None else 0
            # optimistic locking rejects stale expected_revision
            if req.expected_revision != current_rev:
                raise FreightDomainError(
                    "STALE_REVISION_CONFLICT",
                    f"Optimistic lock failed: expected_revision={req.expected_revision}, current={current_rev}",
                    {"expected_revision": req.expected_revision, "current_revision": current_rev},
                )

            existing_rows = conn.execute(
                "SELECT * FROM schema_editions WHERE edition_id != ? AND is_active = 1",
                (req.edition_id,),
            ).fetchall()
            for row in existing_rows:
                other = self._row_to_edition(row)
                # half-open interval overlap detection
                if candidate_window.overlaps(other.window):
                    overlap_conflicts.append(other.edition_id)

            if overlap_conflicts and not req.allow_overlap_override:
                raise FreightDomainError(
                    "SCHEMA_WINDOW_OVERLAP",
                    f"Effective window [{norm_from}, {norm_until}) overlaps existing editions: {overlap_conflicts}",
                    {"conflicting_editions": overlap_conflicts},
                )

            # Replaced versions must not stay active alongside the new rule window.
            for replaced_id in overlap_conflicts:
                conn.execute(
                    "UPDATE schema_editions SET is_active = 0, updated_at_utc = ? WHERE edition_id = ?",
                    (now_iso, replaced_id),
                )
                retired_editions.append(replaced_id)
            # Re-publishing the same edition_id replaces its previous spec entirely.
            prior_same = conn.execute(
                "SELECT is_active FROM schema_editions WHERE edition_id = ?",
                (req.edition_id,),
            ).fetchone()
            if prior_same is not None and int(prior_same["is_active"]) == 1:
                retired_editions.append(req.edition_id)

            next_rev = current_rev + 1
            spec_payload = {
                "corridor_bins": list(req.corridor_bins),
                "tonnage_scale": float(req.tonnage_scale),
                "toll_multiplier": float(req.toll_multiplier),
                "ood_z_threshold": float(req.ood_z_threshold),
                "feature_names": list(req.feature_names),
                "extra_params": req.extra_params,
            }
            conn.execute(
                """
                INSERT INTO schema_editions (
                    edition_id, revision_num, valid_from_utc, valid_until_utc,
                    config_hash, spec_json, is_active, updated_at_utc
                ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                ON CONFLICT(edition_id) DO UPDATE SET
                    revision_num = excluded.revision_num,
                    valid_from_utc = excluded.valid_from_utc,
                    valid_until_utc = excluded.valid_until_utc,
                    config_hash = excluded.config_hash,
                    spec_json = excluded.spec_json,
                    is_active = 1,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (
                    req.edition_id,
                    next_rev,
                    norm_from,
                    norm_until,
                    config_hash,
                    json.dumps(spec_payload, sort_keys=True),
                    now_iso,
                ),
            )
            conn.execute(
                """
                INSERT INTO schema_cursor (
                    singleton_id, active_edition_id, revision_num, config_hash, updated_at_utc
                ) VALUES (1, ?, ?, ?, ?)
                ON CONFLICT(singleton_id) DO UPDATE SET
                    active_edition_id = excluded.active_edition_id,
                    revision_num = excluded.revision_num,
                    config_hash = excluded.config_hash,
                    updated_at_utc = excluded.updated_at_utc
                """,
                (req.edition_id, next_rev, config_hash, now_iso),
            )

        edition = self.get_active_edition()
        self._flush_snapshot_if_configured()
        self._last_overlap_conflicts = overlap_conflicts
        self._last_retired_editions = retired_editions
        return edition, overlap_conflicts

    def last_publish_diagnostics(self) -> dict[str, list[str]]:
        """Expose overlap conflicts and replaced (deactivated) editions of the most recent publish."""
        return {
            "overlap_conflicts": list(getattr(self, "_last_overlap_conflicts", [])),
            "retired_editions": list(getattr(self, "_last_retired_editions", [])),
        }

    def last_retired_editions(self) -> list[str]:
        """Editions deactivated by the most recent publish or rollback (replaced versions)."""
        return list(getattr(self, "_last_retired_editions", []))

    def activate_existing(self, edition_id: str, expected_revision: int) -> tuple[FeatureSchemaEdition, list[str]]:
        """Switch active pointer back to an existing edition under CAS optimistic locking.

        A rollback re-activates the target window, so every currently active edition whose
        half-open window overlaps the restored one is deactivated in the same transaction.
        This keeps at most one live version per UTC instant after a rollback as well.
        """
        now_iso = _utc_now_iso()
        retired_editions: list[str] = []
        with self._storage.write_tx() as conn:
            cursor_row = conn.execute("SELECT * FROM schema_cursor WHERE singleton_id = 1").fetchone()
            current_rev = int(cursor_row["revision_num"]) if cursor_row is not None else 0
            if expected_revision != current_rev:
                raise FreightDomainError(
                    "STALE_REVISION_CONFLICT",
                    f"Rollback lock failed: expected_revision={expected_revision}, current={current_rev}",
                    {"expected_revision": expected_revision, "current_revision": current_rev},
                )
            target = conn.execute(
                "SELECT * FROM schema_editions WHERE edition_id = ?",
                (edition_id,),
            ).fetchone()
            if target is None:
                raise FreightDomainError("EDITION_NOT_FOUND", f"Unknown edition_id: {edition_id}")
            target_edition = self._row_to_edition(target)
            other_rows = conn.execute(
                "SELECT * FROM schema_editions WHERE edition_id != ? AND is_active = 1",
                (edition_id,),
            ).fetchall()
            for row in other_rows:
                other = self._row_to_edition(row)
                if target_edition.window.overlaps(other.window):
                    conn.execute(
                        "UPDATE schema_editions SET is_active = 0, updated_at_utc = ? WHERE edition_id = ?",
                        (now_iso, other.edition_id),
                    )
                    retired_editions.append(other.edition_id)
            next_rev = current_rev + 1
            conn.execute(
                "UPDATE schema_editions SET is_active = 1, revision_num = ?, updated_at_utc = ? WHERE edition_id = ?",
                (next_rev, now_iso, edition_id),
            )
            conn.execute(
                """
                UPDATE schema_cursor
                SET active_edition_id = ?, revision_num = ?, config_hash = ?, updated_at_utc = ?
                WHERE singleton_id = 1
                """,
                (edition_id, next_rev, str(target["config_hash"]), now_iso),
            )
        edition = self.get_active_edition()
        self._flush_snapshot_if_configured()
        self._last_retired_editions = retired_editions
        return edition, retired_editions

    def _flush_snapshot_if_configured(self) -> None:
        if self._snapshot_path is None:
            return
        cursor = self.get_cursor()
        editions = [ed.to_dict() for ed in self.list_all()]
        write_json_atomic(
            self._snapshot_path,
            {
                "cursor": {
                    "active_edition_id": cursor.active_edition_id,
                    "revision_num": cursor.revision_num,
                    "config_hash": cursor.config_hash,
                    "updated_at_utc": cursor.updated_at_utc,
                }
                if cursor
                else None,
                "editions": editions,
            },
        )
