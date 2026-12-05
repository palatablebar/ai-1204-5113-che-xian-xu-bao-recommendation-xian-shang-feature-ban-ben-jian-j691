"""M4 线上特征分布漂移 PSI/JSD 监测、温度缩放概率校准与 OOD 拒识核心引擎。"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from insure_rec_features.binning_compat_bridge.contracts import (
    AlignedFeatureFrame,
    BinningArtifact,
)
from insure_rec_features.drift_circuit_watch.contracts import (
    BatchDriftReport,
    CalibrationSummary,
    CircuitState,
    DriftThresholds,
    FeatureDriftMetric,
    FrameCircuitVerdict,
)


def stable_sigmoid(logit: float) -> float:
    """数值稳定 Sigmoid，防止极端正负 Logits 触发 exp 上溢。"""
    if logit >= 0.0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def binary_nll_with_temperature(
    logits: Sequence[float],
    labels: Sequence[int],
    temperature: float,
) -> float:
    """计算给定温度缩放系数 T 下的平均二元负对数似然（NLL）。"""
    if not logits:
        return 0.0
    inv_t = 1.0 / max(temperature, 1e-6)
    total = 0.0
    for logit, y in zip(logits, labels):
        scaled = float(logit) * inv_t
        y_val = 1.0 if int(y) > 0 else 0.0
        # softplus(scaled) - y * scaled，全程稳定无上溢
        if scaled >= 0.0:
            loss = scaled + math.log1p(math.exp(-scaled)) - y_val * scaled
        else:
            loss = math.log1p(math.exp(scaled)) - y_val * scaled
        total += loss
    return total / len(logits)


def compute_ece(
    probs: Sequence[float],
    labels: Sequence[int],
    n_bins: int = 10,
) -> float:
    """计算等宽置信度分桶期望校准误差（Expected Calibration Error）。"""
    n = len(probs)
    if n == 0:
        return 0.0
    bins = max(2, int(n_bins))
    bucket_probs: list[list[float]] = [[] for _ in range(bins)]
    bucket_labels: list[list[float]] = [[] for _ in range(bins)]
    for p, y in zip(probs, labels):
        clamped = min(max(float(p), 0.0), 1.0)
        idx = min(bins - 1, int(clamped * bins))
        bucket_probs[idx].append(clamped)
        bucket_labels[idx].append(1.0 if int(y) > 0 else 0.0)

    ece = 0.0
    for bp, by in zip(bucket_probs, bucket_labels):
        if not bp:
            continue
        avg_conf = math.fsum(bp) / len(bp)
        avg_acc = math.fsum(by) / len(by)
        ece += (len(bp) / n) * abs(avg_conf - avg_acc)
    return ece


def fit_temperature_scaler(
    logits: Sequence[float],
    labels: Sequence[int],
    ece_bins: int = 10,
) -> CalibrationSummary:
    """使用确定性网格+黄金分割搜索拟合温度缩放参数 T，降低 ECE 与过自信误判。"""
    if len(logits) != len(labels):
        raise ValueError("logits 与 labels 长度必须一致")
    n = len(logits)
    if n == 0:
        return CalibrationSummary(
            temperature=1.0,
            raw_ece=0.0,
            calibrated_ece=0.0,
            raw_nll=0.0,
            calibrated_nll=0.0,
            sample_count=0,
        )

    raw_probs = [stable_sigmoid(float(z)) for z in logits]
    raw_ece = compute_ece(raw_probs, labels, n_bins=ece_bins)
    raw_nll = binary_nll_with_temperature(logits, labels, temperature=1.0)

    # 先粗搜 log(T) ∈ [-1.5, 3.0]，再做黄金分割局部精搜
    grid_points = [-1.5 + 4.5 * i / 45.0 for i in range(46)]
    best_log_t = 0.0
    best_loss = raw_nll
    for lt in grid_points:
        t_cand = math.exp(lt)
        loss = binary_nll_with_temperature(logits, labels, t_cand)
        if loss < best_loss:
            best_loss = loss
            best_log_t = lt

    left = max(-1.5, best_log_t - 0.15)
    right = min(3.0, best_log_t + 0.15)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(30):
        m1 = right - phi * (right - left)
        m2 = left + phi * (right - left)
        l1 = binary_nll_with_temperature(logits, labels, math.exp(m1))
        l2 = binary_nll_with_temperature(logits, labels, math.exp(m2))
        if l1 <= l2:
            right = m2
        else:
            left = m1

    opt_t = math.exp(0.5 * (left + right))
    cal_probs = [stable_sigmoid(float(z) / opt_t) for z in logits]
    cal_ece = compute_ece(cal_probs, labels, n_bins=ece_bins)
    cal_nll = binary_nll_with_temperature(logits, labels, opt_t)

    return CalibrationSummary(
        temperature=round(opt_t, 6),
        raw_ece=round(raw_ece, 6),
        calibrated_ece=round(cal_ece, 6),
        raw_nll=round(raw_nll, 6),
        calibrated_nll=round(cal_nll, 6),
        sample_count=n,
    )


def compute_psi_and_jsd(
    expected_dist: Mapping[str, float],
    actual_dist: Mapping[str, float],
    floor: float = 1e-4,
) -> tuple[float, float]:
    """计算特征分箱分布的 PSI 与 JS 散度（加入极小地板防止 log(0)）。"""
    all_keys = sorted(set(expected_dist) | set(actual_dist))
    if not all_keys:
        return 0.0, 0.0

    exp_raw = [max(float(expected_dist.get(k, 0.0)), floor) for k in all_keys]
    act_raw = [max(float(actual_dist.get(k, 0.0)), floor) for k in all_keys]
    exp_sum = math.fsum(exp_raw)
    act_sum = math.fsum(act_raw)
    exp_p = [v / exp_sum for v in exp_raw]
    act_p = [v / act_sum for v in act_raw]

    psi = 0.0
    jsd = 0.0
    for p, q in zip(exp_p, act_p):
        psi += (q - p) * math.log(q / p)
        m = 0.5 * (p + q)
        jsd += 0.5 * (p * math.log(p / m) + q * math.log(q / m))
    return max(0.0, psi), max(0.0, jsd)


def evaluate_frame_ood_and_circuit(
    frame: AlignedFeatureFrame,
    thresholds: DriftThresholds,
    temperature: float,
    tripped_features: frozenset[str],
) -> FrameCircuitVerdict:
    """对单条对齐特征帧执行物理界限检查、Z-Distance OOD 拒识与校准置信度裁决。"""
    ood_reasons: list[str] = []
    flagged: set[str] = set()

    # 1. 物理/核保业务域越界检查（负车龄、异常超高里程、异常出险等）
    for feat, (low, high) in sorted(thresholds.physical_bounds.items()):
        val = frame.canonical_values.get(feat)
        if val is None:
            continue
        if val < low or val > high:
            flagged.add(feat)
            ood_reasons.append(f"physical_out_of_bounds:{feat}={val:.4g} not in [{low},{high}]")

    # 2. 标准化距离（类马氏白化 L2 距离）与单维极端 Z-Score 检测
    z_values: list[float] = []
    max_abs_z = 0.0
    for feat, z_val in sorted(frame.standardized_values.items()):
        if z_val is None:
            continue
        az = abs(float(z_val))
        z_values.append(float(z_val))
        if az > max_abs_z:
            max_abs_z = az
        if az > thresholds.ood_z_threshold:
            flagged.add(feat)
            ood_reasons.append(f"z_score_ood:{feat}=|{z_val:.2f}|>{thresholds.ood_z_threshold}")

    ood_distance = math.sqrt(math.fsum(z * z for z in z_values)) if z_values else 0.0
    if ood_distance > thresholds.ood_distance_threshold:
        ood_reasons.append(
            f"l2_distance_ood:{ood_distance:.2f}>{thresholds.ood_distance_threshold}"
        )

    # 3. 结合校准温度输出原始与校准后置信度；若样本 OOD，严禁放行未校准高置信度
    raw_conf = (
        round(stable_sigmoid(frame.raw_logit), 6) if frame.raw_logit is not None else None
    )
    cal_conf = (
        round(stable_sigmoid(frame.raw_logit / max(temperature, 1e-6)), 6)
        if frame.raw_logit is not None
        else None
    )

    ood_rejected = len(ood_reasons) > 0
    for tf in tripped_features:
        flagged.add(tf)
    for mf in frame.missing_fields:
        flagged.add(mf)

    if ood_rejected or len(tripped_features) > 0:
        state = CircuitState.OPEN_FALLBACK
    elif len(frame.missing_fields) > 0:
        state = CircuitState.HALF_OPEN_DEGRADED
    else:
        state = CircuitState.CLOSED

    return FrameCircuitVerdict(
        policy_id=frame.policy_id,
        circuit_state=state,
        ood_rejected=ood_rejected,
        ood_distance=round(ood_distance, 6),
        max_abs_z=round(max_abs_z, 6),
        raw_confidence=raw_conf,
        calibrated_confidence=cal_conf,
        flagged_features=tuple(sorted(flagged)),
        ood_reasons=tuple(ood_reasons),
    )


def evaluate_batch_drift(
    frames: Sequence[AlignedFeatureFrame],
    artifact: BinningArtifact,
    thresholds: DriftThresholds,
    temperature: float = 1.0,
) -> BatchDriftReport:
    """计算批次内所有分箱特征的 PSI/JSD 漂移并生成逐样本熔断与 OOD 拒识裁决。"""
    n = len(frames)
    feature_metrics: dict[str, FeatureDriftMetric] = {}
    tripped: list[str] = []
    warned: list[str] = []
    max_psi = 0.0

    for feat, ref_dist in sorted(artifact.reference_bin_distributions.items()):
        counts = {label: 0 for label in ref_dist}
        for frame in frames:
            b_label = frame.bin_indices.get(feat, "B_MISSING")
            counts[b_label] = counts.get(b_label, 0) + 1
        live_dist = {
            label: round(cnt / n, 8) if n > 0 else 0.0 for label, cnt in counts.items()
        }
        psi, jsd = compute_psi_and_jsd(ref_dist, live_dist) if n > 0 else (0.0, 0.0)
        if psi > max_psi:
            max_psi = psi

        if psi >= thresholds.psi_open:
            f_state = CircuitState.OPEN_FALLBACK
            tripped.append(feat)
        elif psi >= thresholds.psi_warn:
            f_state = CircuitState.HALF_OPEN_DEGRADED
            warned.append(feat)
        else:
            f_state = CircuitState.CLOSED

        feature_metrics[feat] = FeatureDriftMetric(
            feature_name=feat,
            psi=round(psi, 6),
            js_divergence=round(jsd, 6),
            status=f_state,
            live_distribution=live_dist,
        )

    tripped_set = frozenset(tripped)
    verdicts: dict[str, FrameCircuitVerdict] = {}
    any_ood = False
    any_missing = False
    for frame in frames:
        verdict = evaluate_frame_ood_and_circuit(
            frame=frame,
            thresholds=thresholds,
            temperature=temperature,
            tripped_features=tripped_set,
        )
        verdicts[frame.policy_id] = verdict
        if verdict.ood_rejected:
            any_ood = True
        if frame.missing_fields:
            any_missing = True

    if tripped or any_ood:
        overall = CircuitState.OPEN_FALLBACK
    elif warned or any_missing:
        overall = CircuitState.HALF_OPEN_DEGRADED
    else:
        overall = CircuitState.CLOSED

    return BatchDriftReport(
        edition_id=artifact.edition_id,
        config_digest=artifact.config_digest,
        overall_state=overall,
        max_psi=round(max_psi, 6),
        tripped_features=tuple(sorted(tripped)),
        feature_metrics=feature_metrics,
        frame_verdicts=verdicts,
    )
