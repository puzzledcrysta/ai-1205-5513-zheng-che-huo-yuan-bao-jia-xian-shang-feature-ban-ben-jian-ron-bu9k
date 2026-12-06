# 规格契约 · freight_bid_feats

## 1. 输入输出数据结构契约

- **`LegacyHaulSnapshot`** (`src/freight_bid_feats/lane_feature_bridge/contracts.py`)
  - 输入字段：`sample_id` (`str`), `lane_code` (`str`), `province_pair` (`str`), `request_ts_utc` (`ISO-8601 UTC`), `schema_version` (`"v1" | "v2"`), `distance_km` (`float | None`), `cargo_tons` (`float | None`), `axle_count` (`int | None`), `estimated_toll_yuan` (`float | None`), `historical_events` (`tuple[dict]`), `metadata` (`dict`)。
  - 空值哨兵：`None`、`""`、`"N/A"` 统一归一化为 `None`，不参与均值/方差求和。
- **`AssembledBidFrame`** (`src/freight_bid_feats/bid_feature_assembler/contracts.py`)
  - 特征向量维度：`6` 维 `tuple[float, ...]`，依次对应 `(norm_distance_km, ton_km_density, axle_load_ratio, toll_per_km, corridor_bin_idx, lane_prior_rate)`。
  - 掩码约定：`validity_mask` 为等长 `6` 维整数元组（`1` 表示观测有效，`0` 表示缺失或填充槽位）；填充槽位 `is_padding=True` 恒置全 `0.0` 与全 `0` 掩码。
  - 批状态三态：`VALID_FRAME`、`EMPTY_BATCH`、`ALL_MISSING_FEATURES`、`PARTIAL_MISSING_FEATURES`。
  - 规则窗口回执：每个 `AssembledSampleRow` 携带 `edition_id`、`config_hash`、`rule_window`（`valid_from_utc`/`valid_until_utc`）与 `routing_reason`；`AssembledBidFrame` 额外携带 `edition_per_sample`（是否为混时窗逐单路由）与 `routing_summary`（各路由原因计数）。

## 1b. 混时窗路由与回执契约

- **逐单路由入口**：`FreightFeatureEngine.assemble_bid_requests(request_id, raw_snapshots, pad_to_batch=None, instant_utc=None, route_windows=False)`，HTTP `POST /v1/features/assemble` 支持 `route_windows` 与 `instant_utc` 透传。
- **路由裁定边界**（`haul_schema_registry.resolve_routing_edition`，按单条 `request_ts_utc` 独立判定，不依赖批内邻居）：
  1. `WINDOW_MATCH`：恰好一个活跃半开窗口 `[valid_from, valid_until)` 覆盖该时刻，采用之。
  2. `OVERLAP_RESOLVED_NEWEST_WINDOW`：遗留脏数据导致多个活跃窗口相交时，取 `valid_from` 最新（并列取 `revision_num`、`edition_id` 最大）的版本作为唯一裁定。
  3. `GAP_BRIDGED_TO_PRIOR_WINDOW`：时刻落在两个窗口之间的空洞，桥接到已开始的最近窗口（滞后旧运单沿用其前置规则窗口）。
  4. `GAP_BEFORE_EARLIEST_CLAMPED` / `GAP_BRIDGED_TO_NEXT_WINDOW`：早于全部窗口时夹到最早窗口。
- **批级裁定**：
  - 未传 `instant_utc` 且批内各单解析出 ≥2 个不同活跃版本 ⇒ 判为**混时窗批**，逐单路由（`PER_SAMPLE_WINDOW`，`decision=MIXED_WINDOW_PER_SAMPLE`）。
  - 否则整批统一走当前版本（`BATCH_UNIFORM`，`decision=UNIFORM_CURRENT_EDITION`），保持下游对齐。
  - 显式 `instant_utc` ⇒ 整批钉在该时刻版本（`decision=BATCH_PINNED_INSTANT`）；显式 `route_windows=True` ⇒ 强制逐单路由（`decision=EXPLICIT_PER_SAMPLE_ROUTING`）。
- **回执**：响应含 `routing_policy`（`mode`/`decision`/`frame_edition_id`/`distinct_rule_windows`）与 `routing_receipt`（逐单 `sample_id`、`request_ts_utc`、`edition_id`、`config_hash`、`rule_window`、`routing_reason`）。

## 1c. 版本失效与幂等契约

- **发版失效**：`publish_with_cas` 在 `allow_overlap_override=True` 且新窗口与现存活跃版本相交时，**同一事务内**将相交的旧版本置 `is_active=0`；返回值新增 `retired_editions`。由此任一 UTC 时刻最多命中一个活跃版本。
- **回滚失效**：`activate_existing` 恢复目标版本时，将与之窗口相交的其它活跃版本置 `is_active=0`（`rollback_to_edition` / `last_rollback_retired_editions()` 可查）。
- **审计幂等**：`haul_audit_log` 以 `(request_id, frame_digest)` 为幂等键；同一运单重试命中相同帧摘要时返回既有 `audit_id` 且 `deduplicated=True`，不新增台账行（`total_frames` 不重复累加）。

## 2. 核心数学公式与数值容限

1. **跨版本走廊归一化 (`lane_feature_bridge`)**：
   - `norm_distance_km = distance_km / corridor_bins[-1]`
   - `ton_km_density = log1p((cargo_tons / tonnage_scale) * distance_km) / log1p(corridor_bins[-1])`
   - `axle_load_ratio = (cargo_tons / axle_count) / (tonnage_scale / 4.0)`
   - `toll_per_km = (estimated_toll_yuan * toll_multiplier) / distance_km`
2. **Welford 单趟方差与偏移免疫 (`toll_drift_detector`)**：
   - 递推更新：`delta = x - mean_prev`, `mean = mean_prev + delta / k`, `m2 += delta * (x - mean)`；方差 `var = max(0.0, m2 / n)`。
   - 标准化分母：`stddev = sqrt(var + eps)`，默认 `eps = 1e-8`，在 `1e5` 大偏移或零方差常数序列下不产生 `NaN/Inf`。
3. **温度缩放置信度与 OOD 距离 (`cold_lane_fallback`)**：
   - 标准化距离 `d_ood = sqrt(mean(z_i^2))`，当 `d_ood > ood_z_threshold` 时置 `ood_rejected=True` 并将 `calibrated_confidence` 限制在 `<= 0.25`。
4. **批不变性容限**：`batch=1` 与 `batch=8` 动态补齐对同一样本特征向量误差 `< 1e-6`，且 `frame_digest` 完全一致。

## 3. 退化样本原因码

| 状态/原因码 | 触发条件 | 下游处理 |
|---|---|---|
| `EMPTY_BATCH` | 请求列表为空或全部为填充槽位 | 返回 0 样本安全帧并落盘审计 |
| `ALL_MISSING_FEATURES` | 全部观测字段缺失或非有限数值 | 保持 `validity_mask` 观测位全 0 并触发冷启基线 |
| `SCHEMA_WINDOW_OVERLAP` | 新版 UTC `[valid_from, valid_until)` 与现存版本相交 | 拒绝发布并返回冲突版本列表；`allow_overlap_override=True` 时改为失效被替代版本并返回 `retired_editions` |
| `STALE_REVISION_CONFLICT` | `expected_revision` 与当前数据库游标不匹配 | SQLite `BEGIN IMMEDIATE` 事务回滚，返回 HTTP 409 |
| `OOD_REJECTED_*` | `ood_distance > ood_z_threshold` | 标记拒识并下调校准置信度 |
| `SCHEMA_WINDOW_MISS` | 单点查询（`edition_at`）无任何活跃版本覆盖该时刻 | 抛出异常（严格单点查询语义）；批装配走 `resolve_routing_edition` 的空洞桥接策略 |
