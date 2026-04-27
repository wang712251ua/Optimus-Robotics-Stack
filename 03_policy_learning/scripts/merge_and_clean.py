#!/usr/bin/env python3
"""
merge_and_clean.py
职责：清洗并合并所有轮次的action_trace数据

清洗策略：
  1. 过滤obstacles_3d为空且action极小的帧
     （转弯中感知消失但有action的帧保留，是有价值的时序信号）

  2. 过滤audit_slot[0]连续为-1.0超过20帧的片段
     （VLA和YOLO长期不一致说明感知质量差，该片段不可信）

  3. 过滤连续相同action超过50帧的片段
     （车卡住或操控没有变化，对训练无意义）

  4. 合并所有轮次，打乱顺序
     （避免训练时过拟合某个特定模式）

  5. 输出统计报告
     （每轮保留率、总帧数、action分布）

使用方法：
  python3 merge_and_clean.py                        # 清洗当前目录所有轮次
  python3 merge_and_clean.py --input_dir ./data     # 指定输入目录
  python3 merge_and_clean.py --no_shuffle           # 不打乱顺序（调试用）
  python3 merge_and_clean.py --output merged.json   # 指定输出文件名
"""

import json
import glob
import os
import random
import argparse
from collections import Counter

# ── 清洗参数（修改这里调整清洗严格程度）────────────────────────────────────

# 策略1：感知为空时action阈值，低于此值且无感知则过滤
ACTION_THRESHOLD       = 0.05

# 策略2：audit_slot连续-1.0超过此帧数则过滤该片段
AUDIT_FAIL_MAX_CONSECUTIVE = 20

# 策略3：相同action连续超过此帧数则过滤
SAME_ACTION_MAX_CONSECUTIVE = 50

# action相同的判断精度（round到几位小数）
ACTION_ROUND_DIGITS = 2


# ── 单帧合法性检查 ────────────────────────────────────────────────────────────

def has_valid_perception(frame: dict) -> bool:
    """检查帧是否有有效感知数据"""
    obs = frame.get("observation", {})
    return (
        len(obs.get("obstacles_3d", [])) > 0 or
        len(obs.get("obstacles_2d", [])) > 0 or
        len(obs.get("yolo_image_coords", [])) > 0
    )


def has_valid_action(frame: dict) -> bool:
    """检查帧是否有有效action"""
    action = frame.get("action", {})
    return (
        abs(action.get("linear_x",  0.0)) > ACTION_THRESHOLD or
        abs(action.get("angular_z", 0.0)) > ACTION_THRESHOLD
    )


def get_action_key(frame: dict) -> tuple:
    """获取action的离散化key，用于检测连续相同action"""
    action = frame.get("action", {})
    return (
        round(action.get("linear_x",  0.0), ACTION_ROUND_DIGITS),
        round(action.get("angular_z", 0.0), ACTION_ROUND_DIGITS)
    )


# ── 策略1：基础过滤 ───────────────────────────────────────────────────────────

def filter_basic(frames: list) -> tuple:
    """
    策略1：过滤无感知且无action的帧
    保留：有感知 OR 有action（转弯中感知消失的帧保留）
    过滤：无感知 AND 无action（静止且看不到任何东西）
    """
    kept     = []
    filtered = 0
    for frame in frames:
        if has_valid_perception(frame) or has_valid_action(frame):
            kept.append(frame)
        else:
            filtered += 1
    return kept, filtered


# ── 策略2：audit连续失败片段过滤 ─────────────────────────────────────────────

def filter_audit_consecutive(frames: list) -> tuple:
    """
    策略2：过滤audit_slot[0]连续-1.0超过阈值的片段
    连续失败说明VLA和YOLO长期不一致，该段感知不可信
    """
    if not frames:
        return frames, 0

    # 标记每帧是否在连续失败片段内
    n          = len(frames)
    to_remove  = [False] * n

    consecutive = 0
    seg_start   = 0

    for i, frame in enumerate(frames):
        audit = frame.get("meta", {}).get("audit_slot", [0.0])
        slot0 = audit[0] if len(audit) > 0 else 0.0

        if slot0 == -1.0:
            if consecutive == 0:
                seg_start = i
            consecutive += 1
        else:
            if consecutive > AUDIT_FAIL_MAX_CONSECUTIVE:
                for j in range(seg_start, i):
                    to_remove[j] = True
            consecutive = 0

    # 处理末尾片段
    if consecutive > AUDIT_FAIL_MAX_CONSECUTIVE:
        for j in range(seg_start, n):
            to_remove[j] = True

    kept     = [f for i, f in enumerate(frames) if not to_remove[i]]
    filtered = sum(to_remove)
    return kept, filtered


# ── 策略3：连续相同action过滤 ────────────────────────────────────────────────

def filter_same_action_consecutive(frames: list) -> tuple:
    """
    策略3：过滤连续相同action超过阈值的片段
    车卡住或长直线行驶超过50帧，对模型学习避障无意义
    注意：只过滤中间重复帧，保留片段首尾各5帧（有变化价值）
    """
    if not frames:
        return frames, 0

    n         = len(frames)
    to_remove = [False] * n

    i = 0
    while i < n:
        key   = get_action_key(frames[i])
        j     = i + 1
        while j < n and get_action_key(frames[j]) == key:
            j += 1
        seg_len = j - i
        if seg_len > SAME_ACTION_MAX_CONSECUTIVE:
            # 保留首5帧和尾5帧，过滤中间
            keep_head = min(5, seg_len)
            keep_tail = min(5, seg_len - keep_head)
            for k in range(i + keep_head, j - keep_tail):
                to_remove[k] = True
        i = j

    kept     = [f for i, f in enumerate(frames) if not to_remove[i]]
    filtered = sum(to_remove)
    return kept, filtered


# ── 单文件清洗 ────────────────────────────────────────────────────────────────

def clean_file(filepath: str) -> tuple:
    """
    清洗单个json文件
    返回 (cleaned_frames, report_dict)
    """
    with open(filepath) as f:
        raw = json.load(f)

    # 兼容新旧格式
    if isinstance(raw, dict) and "traces" in raw:
        frames     = raw["traces"]
        session_id = raw.get("session_id", "unknown")
    else:
        frames     = raw
        session_id = "legacy"

    original_count = len(frames)

    # 依次应用三个策略
    frames, n1 = filter_basic(frames)
    frames, n2 = filter_audit_consecutive(frames)
    frames, n3 = filter_same_action_consecutive(frames)

    kept_count = len(frames)
    keep_rate  = kept_count / original_count * 100 if original_count > 0 else 0

    report = {
        "file":           os.path.basename(filepath),
        "session_id":     session_id,
        "original":       original_count,
        "after_basic":    original_count - n1,
        "after_audit":    original_count - n1 - n2,
        "after_same_act": kept_count,
        "filtered_basic": n1,
        "filtered_audit": n2,
        "filtered_same":  n3,
        "kept":           kept_count,
        "keep_rate":      round(keep_rate, 1)
    }

    return frames, report


# ── action分布统计 ────────────────────────────────────────────────────────────

def compute_action_stats(frames: list) -> dict:
    """统计action分布"""
    linear_vals  = [f["action"]["linear_x"]  for f in frames]
    angular_vals = [f["action"]["angular_z"] for f in frames]

    def stats(vals):
        if not vals:
            return {}
        return {
            "min":  round(min(vals), 3),
            "max":  round(max(vals), 3),
            "mean": round(sum(vals) / len(vals), 3),
            "nonzero_pct": round(
                sum(1 for v in vals if abs(v) > ACTION_THRESHOLD)
                / len(vals) * 100, 1)
        }

    # 统计action类型分布
    action_types = Counter()
    for f in frames:
        lx = f["action"]["linear_x"]
        az = f["action"]["angular_z"]
        if abs(lx) > ACTION_THRESHOLD and abs(az) < ACTION_THRESHOLD:
            action_types["直行"] += 1
        elif abs(lx) < ACTION_THRESHOLD and abs(az) > ACTION_THRESHOLD:
            action_types["转弯"] += 1
        elif abs(lx) > ACTION_THRESHOLD and abs(az) > ACTION_THRESHOLD:
            action_types["斜线"] += 1
        else:
            action_types["静止"] += 1

    return {
        "linear_x":   stats(linear_vals),
        "angular_z":  stats(angular_vals),
        "action_type_distribution": dict(action_types)
    }


# ── 主程序 ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='数据清洗合并工具')
    parser.add_argument('--input_dir', default='.',
                        help='输入目录（默认当前目录）')
    parser.add_argument('--output',    default='action_trace_merged.json',
                        help='输出文件名')
    parser.add_argument('--no_shuffle', action='store_true',
                        help='不打乱顺序（调试用）')
    parser.add_argument('--min_keep_rate', type=float, default=20.0,
                        help='最低保留率，低于此值的轮次跳过（默认20%%）')
    args = parser.parse_args()

    # 找到所有轮次文件
    pattern = os.path.join(args.input_dir, 'action_trace_round*.json')
    files   = sorted(glob.glob(pattern))

    if not files:
        print(f"❌ 找不到数据文件: {pattern}")
        return

    print(f"\n📂 找到 {len(files)} 个轮次文件\n")
    print(f"{'─'*65}")

    all_frames = []
    reports    = []
    skipped    = []

    for filepath in files:
        frames, report = clean_file(filepath)

        # 保留率太低的轮次跳过
        if report["keep_rate"] < args.min_keep_rate:
            print(f"⚠️  跳过 {report['file']} "
                  f"(保留率{report['keep_rate']}% < {args.min_keep_rate}%)")
            skipped.append(report)
            continue

        print(f"✅ {report['file']}")
        print(f"   原始:{report['original']:5d} → "
              f"基础过滤:{report['after_basic']:5d} → "
              f"审计过滤:{report['after_audit']:5d} → "
              f"重复过滤:{report['after_same_act']:5d} "
              f"| 保留率:{report['keep_rate']}%")

        all_frames.extend(frames)
        reports.append(report)

    print(f"{'─'*65}")
    print(f"\n合并前总帧数: {sum(r['original'] for r in reports + skipped)}")
    print(f"清洗后总帧数: {len(all_frames)}")
    print(f"跳过轮次:     {len(skipped)}")

    if not all_frames:
        print("❌ 清洗后没有剩余数据")
        return

    # 策略4：打乱顺序
    if not args.no_shuffle:
        random.shuffle(all_frames)
        print(f"🔀 已打乱顺序")

    # action统计
    action_stats = compute_action_stats(all_frames)
    print(f"\n📊 Action分布:")
    print(f"   直行: {action_stats['action_type_distribution'].get('直行', 0)}帧")
    print(f"   转弯: {action_stats['action_type_distribution'].get('转弯', 0)}帧")
    print(f"   斜线: {action_stats['action_type_distribution'].get('斜线', 0)}帧")
    print(f"   静止: {action_stats['action_type_distribution'].get('静止', 0)}帧")

    # 保存合并文件
    output = {
        "total_frames":  len(all_frames),
        "source_rounds": len(reports),
        "action_stats":  action_stats,
        "clean_reports": reports,
        "traces":        all_frames
    }

    output_path = os.path.join(args.input_dir, args.output)
    with open(output_path, 'w') as f:
        json.dump(output, f, indent=2)

    print(f"\n💾 已保存到: {output_path}")
    print(f"   总帧数: {len(all_frames)}")

    # 下一步提示
    print(f"\n下一步：")
    print(f"  python3 graph_constructor.py {output_path}")
    print(f"  → 生成 dataset.pt 供encoder训练\n")


if __name__ == '__main__':
    main()
