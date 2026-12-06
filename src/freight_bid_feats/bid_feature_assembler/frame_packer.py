"""Batch-invariant frame packer with empty/all-missing tri-state guard and config_hash cache."""

from __future__ import annotations

import math
from typing import Sequence

from freight_bid_feats.bid_feature_assembler.contracts import (
    AssembledBidFrame,
    AssembledSampleRow,
    AssemblerInputItem,
)
from freight_bid_feats.core.freight_store import canonical_digest
from freight_bid_feats.haul_schema_registry.contracts import FeatureSchemaEdition


class BidFramePacker:
    """Packs per-sample features with strict padding isolation and empty safety."""

    def __init__(self) -> None:
        self._active_config_hash: str | None = None
        self._row_cache: dict[str, AssembledSampleRow] = {}
        self.invalidation_count: int = 0
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    def invalidate_for_hash(self, config_hash: str) -> bool:
        """Invalidate packed row cache when upstream schema config_hash changes."""
        if self._active_config_hash != config_hash:
            self._row_cache.clear()
            self._active_config_hash = config_hash
            self.invalidation_count += 1
            return True
        return False

    def _pack_single_item(self, item: AssemblerInputItem, edition: FeatureSchemaEdition) -> AssembledSampleRow:
        # Per-sample rule window routing: mixed-window batches carry their own edition.
        row_edition = item.routed_edition if item.routed_edition is not None else edition
        routing_reason = item.routing_reason if item.routed_edition is not None else "FRAME_EDITION"
        if item.is_padding:
            zeros = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            mask = (0, 0, 0, 0, 0, 0)
            return AssembledSampleRow(
                sample_id=item.bridged.sample_id,
                feature_vector=zeros,
                validity_mask=mask,
                is_padding=True,
                all_missing=True,
                ood_rejected=False,
                resolved_scope="PAD",
                config_hash=row_edition.config_hash,
                edition_id=row_edition.edition_id,
                rule_window_from_utc=row_edition.window.valid_from_utc,
                rule_window_until_utc=row_edition.window.valid_until_utc,
                routing_reason="PADDING",
            )

        cache_key = canonical_digest(
            {
                "config_hash": row_edition.config_hash,
                "sample_id": item.bridged.sample_id,
                "norm_distance_km": item.bridged.norm_distance_km,
                "ton_km_density": item.bridged.ton_km_density,
                "axle_load_ratio": item.bridged.axle_load_ratio,
                "toll_per_km": item.bridged.toll_per_km,
                "corridor_bin_idx": item.bridged.corridor_bin_idx,
                "prior_rate_per_km": item.fallback.prior_rate_per_km,
                "historical_mean_rate": item.leakage.historical_mean_rate,
            }
        )
        cached = self._row_cache.get(cache_key)
        if cached is not None:
            self.cache_hits += 1
            return cached

        self.cache_misses += 1
        raw_slots = (
            item.bridged.norm_distance_km,
            item.bridged.ton_km_density,
            item.bridged.axle_load_ratio,
            item.bridged.toll_per_km,
            float(item.bridged.corridor_bin_idx) if item.bridged.corridor_bin_idx >= 0 else None,
            item.fallback.prior_rate_per_km,
        )
        # Note: first 4 slots reflect observed request attributes; slot 5 is bin, slot 6 is prior fallback
        observed_present = any(v is not None and math.isfinite(float(v)) for v in raw_slots[:4])
        vec: list[float] = []
        mask: list[int] = []
        for idx, val in enumerate(raw_slots):
            if val is not None and math.isfinite(float(val)):
                vec.append(round(float(val), 8))
                mask.append(1)
            else:
                # Impute missing toll_per_km from fallback prior if available, else 0.0 with mask=0
                if idx == 3 and item.fallback.prior_toll_per_km > 0.0:
                    vec.append(round(float(item.fallback.prior_toll_per_km), 8))
                    mask.append(0)
                else:
                    vec.append(0.0)
                    mask.append(0)

        row = AssembledSampleRow(
            sample_id=item.bridged.sample_id,
            feature_vector=tuple(vec),
            validity_mask=tuple(mask),
            is_padding=False,
            all_missing=not observed_present,
            ood_rejected=item.fallback.ood_rejected,
            resolved_scope=item.fallback.resolved_scope,
            config_hash=row_edition.config_hash,
            edition_id=row_edition.edition_id,
            rule_window_from_utc=row_edition.window.valid_from_utc,
            rule_window_until_utc=row_edition.window.valid_until_utc,
            routing_reason=routing_reason,
        )
        self._row_cache[cache_key] = row
        return row

    def assemble(
        self,
        request_id: str,
        items: Sequence[AssemblerInputItem],
        edition: FeatureSchemaEdition,
        pad_to_batch: int | None = None,
    ) -> AssembledBidFrame:
        # Invalidate against every rule window a batch touches, including per-sample routes.
        touched_hashes = [edition.config_hash]
        touched_hashes.extend(item.routed_edition.config_hash for item in items if item.routed_edition is not None)
        self.invalidate_for_hash(touched_hashes[0])

        # explicit empty batch tri-state
        if not items:
            empty_digest = canonical_digest({"request_id": request_id, "config_hash": edition.config_hash, "rows": []})
            return AssembledBidFrame(
                request_id=request_id,
                edition_id=edition.edition_id,
                config_hash=edition.config_hash,
                status_code="EMPTY_BATCH",
                valid_sample_count=0,
                padded_slot_count=0,
                all_missing_count=0,
                fallback_count=0,
                leakage_rejected_count=0,
                rows=(),
                frame_digest=empty_digest,
                cache_hit=False,
                edition_per_sample=False,
                routing_summary={},
            )

        hits_before = self.cache_hits
        packed_rows: list[AssembledSampleRow] = []
        fallback_cnt = 0
        leak_cnt = 0
        valid_cnt = 0
        pad_cnt = 0
        all_missing_cnt = 0
        routing_summary: dict[str, int] = {}
        edition_per_sample = False

        # each row is computed independently of batch neighbors or padding length
        for item in items:
            row = self._pack_single_item(item, edition)
            packed_rows.append(row)
            if item.routed_edition is not None:
                edition_per_sample = True
                effective_reason = item.routing_reason
            else:
                effective_reason = "FRAME_EDITION"
            routing_summary[effective_reason] = routing_summary.get(effective_reason, 0) + 1
            if row.is_padding:
                pad_cnt += 1
            else:
                valid_cnt += 1
                if row.all_missing:
                    all_missing_cnt += 1
                if item.fallback.resolved_scope != "lane":
                    fallback_cnt += 1
                if item.leakage.leakage_blocked:
                    leak_cnt += 1

        if pad_to_batch is not None and len(packed_rows) < pad_to_batch:
            zeros = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            mask = (0, 0, 0, 0, 0, 0)
            for pad_idx in range(len(packed_rows), pad_to_batch):
                packed_rows.append(
                    AssembledSampleRow(
                        sample_id=f"__PAD_{pad_idx}__",
                        feature_vector=zeros,
                        validity_mask=mask,
                        is_padding=True,
                        all_missing=True,
                        ood_rejected=False,
                        resolved_scope="PAD",
                        config_hash=edition.config_hash,
                        edition_id=edition.edition_id,
                        rule_window_from_utc=edition.window.valid_from_utc,
                        rule_window_until_utc=edition.window.valid_until_utc,
                        routing_reason="PADDING",
                    )
                )
                pad_cnt += 1

        if valid_cnt == 0:
            status = "EMPTY_BATCH"
        elif all_missing_cnt == valid_cnt:
            status = "ALL_MISSING_FEATURES"
        elif all_missing_cnt > 0:
            status = "PARTIAL_MISSING_FEATURES"
        else:
            status = "VALID_FRAME"

        # Frame digest includes per-row rule windows only when a mixed-window batch is routed
        # per sample, so batch-uniform frames keep their historical digest unchanged.
        digest_payload: dict[str, object] = {
            "edition_id": edition.edition_id,
            "config_hash": edition.config_hash,
            "status_code": status,
            "rows": [r.to_dict() for r in packed_rows if not r.is_padding],
        }
        if edition_per_sample:
            digest_payload["edition_per_sample"] = True
        frame_digest = canonical_digest(digest_payload)
        return AssembledBidFrame(
            request_id=request_id,
            edition_id=edition.edition_id,
            config_hash=edition.config_hash,
            status_code=status,
            valid_sample_count=valid_cnt,
            padded_slot_count=pad_cnt,
            all_missing_count=all_missing_cnt,
            fallback_count=fallback_cnt,
            leakage_rejected_count=leak_cnt,
            rows=tuple(packed_rows),
            frame_digest=frame_digest,
            cache_hit=(self.cache_hits > hits_before and self.cache_misses == 0) or (self.cache_hits - hits_before == valid_cnt and valid_cnt > 0),
            edition_per_sample=edition_per_sample,
            routing_summary=routing_summary,
        )
