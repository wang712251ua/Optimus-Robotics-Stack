#!/usr/bin/env python3
"""
claude_scorer.py
================
Step 1: Use Claude API to semantically score all 18 groups (72 trajectories)
in grpo_trace.json. Results are written back to the xai_interface field.

Purpose:
  - Compute 4 semantic features from ppo_trace.h5 for each trajectory
  - Call Claude API once per group (4 trajectories per call, 18 calls total)
  - Claude outputs deepseek_score / preference_rank / reward_patch
  - Write results back to grpo_trace.json xai_interface fields

Design decisions:
  - All 18 groups are scored (for xai project data archive)
  - adapter_train.py will only USE batch006 scores for training
  - Claude does NOT see formula score/rank/advantage/episode_return
  - Claude scores independently without being influenced by formula results

Usage:
  cd ~/Robotics/my_scripts
  export ANTHROPIC_API_KEY="your_key"
  python3 claude_scorer.py

Output:
  /home/ubuntu/Robotics/my_scripts/phase6/grpo_trace.json  (updated in-place)
  /home/ubuntu/Robotics/my_scripts/phase6/claude_score_report.json
"""

import json
import time
import h5py
import numpy as np
from pathlib import Path
import anthropic

# ── 路径配置 ──────────────────────────────────────────────────────────────────
GRPO_TRACE_PATH = Path('/home/ubuntu/Robotics/my_scripts/phase6/grpo_trace.json')
H5_BASE_PATH    = Path('/home/ubuntu/Robotics/data/corridor')
REPORT_PATH     = Path('/home/ubuntu/Robotics/my_scripts/phase6/claude_score_report.json')

# ── Claude API 配置 ───────────────────────────────────────────────────────────
CLAUDE_MODEL    = 'claude-haiku-4-5-20251001'
MAX_TOKENS      = 1000
API_RETRY       = 3
API_RETRY_DELAY = 5.0

# ── 特征计算参数 ──────────────────────────────────────────────────────────────
TURNING_THRESHOLD = 0.3   # abs(angular_z) > this value counts as turning frame

# ── 系统提示词 ────────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a robot trajectory quality evaluator.
The robot navigates an obstacle avoidance scenario to reach a target goal.
Obstacles are parked vehicles. Target distance varies by training stage (typically 10-50m).
Evaluate trajectory quality based on the provided metrics only.
Do NOT infer or guess any information not explicitly provided.
Output ONLY valid JSON with no additional text."""

# ══════════════════════════════════════════════════════════════════════════════
# Feature computation from h5
# ══════════════════════════════════════════════════════════════════════════════

def compute_features(ep_key: str, batch: str) -> dict | None:
    """
    从 ppo_trace.h5 计算轨迹的4个语义特征。
    obs[69] = dist/50，还原为实际距离（米）。
    返回 None 表示读取失败。
    """
    h5_path = H5_BASE_PATH / batch / 'ppo_trace.h5'
    if not h5_path.exists():
        print(f'  ⚠️  h5 不存在: {h5_path}')
        return None

    try:
        with h5py.File(h5_path, 'r') as f:
            if ep_key not in f:
                print(f'  ⚠️  ep_key {ep_key} not found in {h5_path}')
                return None
            obs    = f[ep_key]['obs'][:]     # (T, 88)
            action = f[ep_key]['action'][:]  # (T, 2)

        T = len(obs)
        dist_to_goal  = obs[:, 69] * 50.0   # restore to meters

        avg_dist      = float(dist_to_goal.mean())
        closest       = float(dist_to_goal.min())
        initial_dist  = float(dist_to_goal[0])
        final_dist    = float(dist_to_goal[-1])
        progress_rate = float((initial_dist - final_dist) / max(T, 1))
        turning_ratio = float((np.abs(action[:, 1]) > TURNING_THRESHOLD).mean())

        return {
            'avg_dist_to_goal': round(avg_dist,      2),
            'closest_approach': round(closest,        2),
            'progress_rate':    round(progress_rate,  4),
            'turning_ratio':    round(turning_ratio,  3),
            'episode_length':   T,
        }

    except Exception as e:
        print(f'  ❌ Feature computation failed for {ep_key}: {e}')
        return None


# ══════════════════════════════════════════════════════════════════════════════
# Prompt builder
# ══════════════════════════════════════════════════════════════════════════════

def build_prompt(group_data: list) -> str:
    """
    构建发给 Claude 的用户消息。
    不包含公式 score/rank/advantage/episode_return，避免 Claude 抄答案。
    """
    lines = []
    for i, item in enumerate(group_data):
        f = item['features']
        lines.append(
            f"[{i}] success={str(item['success']).lower()} "
            f"collision={str(item['collision']).lower()} "
            f"steps={f['episode_length']}\n"
            f"     avg_dist_to_goal={f['avg_dist_to_goal']}m  "
            f"closest_approach={f['closest_approach']}m\n"
            f"     progress_rate={f['progress_rate']}m/step  "
            f"turning_ratio={f['turning_ratio']}"
        )

    traj_block = '\n'.join(lines)
    n = len(group_data)

    return f"""Evaluate {n} robot corridor navigation trajectories from the same scene.

Trajectory data:
{traj_block}

Field definitions:
- success: whether the robot reached the target
- collision: whether a collision occurred
- steps: total steps taken (fewer is better)
- avg_dist_to_goal: mean distance to target over entire episode (meters, lower is better)
- closest_approach: minimum distance to target achieved (meters, lower is better, <2.5m = success zone)
- progress_rate: average meters closer to target per step (higher is better)
- turning_ratio: fraction of steps with sharp turns abs(angular_z)>0.3 (lower = smoother path)

Evaluation criteria (in order of importance):
1. Whether the robot successfully reached the target (most important)
2. Whether a collision occurred
3. Path efficiency: high progress_rate and low turning_ratio
4. For failed trajectories: closest_approach shows "almost succeeded" vs "never got close"

Requirements:
- Score each trajectory independently (0.0 to 1.0)
- Assign group preference rank (1=best, {n}=worst), no ties allowed
- One sentence describing the key characteristic of each trajectory
- Ranks must be strictly unique (1, 2, 3, 4 with no ties). If metrics are similar, use step count or turning_ratio as tiebreaker.

Output ONLY this JSON structure:
{{
  "evaluations": [
    {{"index": 0, "score": 0.85, "rank": 2, "reasoning": "..."}},
    {{"index": 1, "score": 0.92, "rank": 1, "reasoning": "..."}},
    {{"index": 2, "score": 0.60, "rank": 3, "reasoning": "..."}},
    {{"index": 3, "score": 0.45, "rank": 4, "reasoning": "..."}}
  ]
}}"""


# ══════════════════════════════════════════════════════════════════════════════
# Claude API call
# ══════════════════════════════════════════════════════════════════════════════

def call_claude(client: anthropic.Anthropic, prompt: str, group_id: str) -> list | None:
    """
    调用 Claude API，返回 evaluations 列表。
    失败时最多重试 API_RETRY 次。
    """
    for attempt in range(1, API_RETRY + 1):
        try:
            response = client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                messages=[{'role': 'user', 'content': prompt}]
            )

            raw_text = response.content[0].text.strip()

            # 去除可能的 markdown 代码块
            if raw_text.startswith('```'):
                raw_text = raw_text.split('```')[1]
                if raw_text.startswith('json'):
                    raw_text = raw_text[4:]
            raw_text = raw_text.strip()

            parsed = json.loads(raw_text)
            return parsed.get('evaluations', [])

        except Exception as e:
            print(f'  ⚠️  API call failed (attempt {attempt}/{API_RETRY}): {e}')
            if attempt < API_RETRY:
                time.sleep(API_RETRY_DELAY)

    print(f'  ❌ All retries failed for {group_id}')
    return None

def validate_evaluations(evaluations: list, n: int) -> tuple[bool, str]:
    if not isinstance(evaluations, list) or len(evaluations) != n:
        return False, f"expected {n} evaluations, got {len(evaluations) if isinstance(evaluations, list) else 'non-list'}"
    indices = sorted(int(ev.get('index', -1)) for ev in evaluations)
    ranks   = sorted(int(ev.get('rank',  -1)) for ev in evaluations)
    if indices != list(range(n)):
        return False, f"bad indices: {indices}"
    if ranks != list(range(1, n + 1)):
        return False, f"bad ranks: {ranks}"
    for ev in evaluations:
        score = float(ev.get('score', -1))
        if not (0.0 <= score <= 1.0):
            return False, f"score out of range: {score}"
    return True, 'ok'
# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print('=' * 56)
    print('  Claude Scorer — GRPO Trajectory Semantic Scoring')
    print('=' * 56)

    # 初始化 Claude 客户端（从环境变量读取 API key）
    client = anthropic.Anthropic()

    # 加载 grpo_trace.json
    with open(GRPO_TRACE_PATH) as f:
        data = json.load(f)
    print(f'📂 Loaded grpo_trace.json: {len(data)} records')

    # 备份原始文件（只在第一次运行时备份，不覆盖已有备份）
    backup_path = GRPO_TRACE_PATH.with_suffix('.json.bak')
    if not backup_path.exists():
        with open(backup_path, 'w') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f'🛡️  Backup saved: {backup_path}')

    # 按 group_id 分组，保持原始顺序
    groups: dict[str, list] = {}
    for record in data:
        gid = record['group_id']
        if gid not in groups:
            groups[gid] = []
        groups[gid].append(record)

    print(f'📊 Total groups: {len(groups)}\n')

    # 统计
    stats = {
        'total_groups':   len(groups),
        'scored_groups':  0,
        'skipped_groups': 0,
        'group_results':  [],
    }

    # 逐组处理
    for g_idx, (group_id, records) in enumerate(groups.items()):
        batch = records[0]['batch']
        print(f'── Group {g_idx+1}/{len(groups)}: {group_id} '
              f'(batch={batch}, {len(records)} trajectories) ──')

        # 跳过已打分的组（支持断点续跑）
        already_scored = all(
            r['xai_interface']['deepseek_score'] is not None
            for r in records
        )
        if already_scored:
            print(f'  ✅ Already scored, skipping')
            stats['skipped_groups'] += 1
            continue

        # 计算每条轨迹的语义特征
        group_data = []
        skip_group = False
        for r in records:
            feat = compute_features(r['ep_key'], r['batch'])
            if feat is None:
                print(f'  ❌ Feature computation failed for {r["ep_key"]}, skipping group')
                skip_group = True
                break
            group_data.append({
                'ep_key':    r['ep_key'],
                'success':   r['success'],
                'collision': r['collision'],
                'features':  feat,
            })

        if skip_group:
            stats['skipped_groups'] += 1
            continue

        # 打印特征供调试
        for i, item in enumerate(group_data):
            f = item['features']
            print(f'  [{i}] success={item["success"]} collision={item["collision"]} '
                  f'steps={f["episode_length"]} '
                  f'avg_dist={f["avg_dist_to_goal"]}m '
                  f'closest={f["closest_approach"]}m '
                  f'progress={f["progress_rate"]} '
                  f'turning={f["turning_ratio"]}')

        # 调用 Claude API
        prompt      = build_prompt(group_data)
        evaluations = call_claude(client, prompt, group_id)

        if evaluations is None:
            stats['skipped_groups'] += 1
            continue

        # 写回 grpo_trace.json
        group_result = {'group_id': group_id, 'evaluations': []}

        ok, msg = validate_evaluations(evaluations, len(records))
        if not ok:
            print(f'  ❌ Invalid Claude output for {group_id}: {msg}')
            stats['skipped_groups'] += 1
            continue

        for ev in evaluations:
            idx = ev['index']
            if idx >= len(records):
                print(f'  ⚠️  index {idx} out of range, skipping')
                continue

            record = records[idx]
            record['xai_interface']['deepseek_score']  = round(float(ev['score']), 4)
            record['xai_interface']['preference_rank'] = int(ev['rank'])
            record['xai_interface']['reward_patch']    = str(ev['reasoning'])

            print(f'  [{idx}] score={ev["score"]:.3f} rank={ev["rank"]} '
                  f'| {ev["reasoning"]}')

            group_result['evaluations'].append({
                'ep_key':          record['ep_key'],
                'deepseek_score':  record['xai_interface']['deepseek_score'],
                'preference_rank': record['xai_interface']['preference_rank'],
                'formula_score':   record['score'],
                'formula_rank':    record['rank'],
                'reward_patch':    record['xai_interface']['reward_patch'],
            })

        stats['scored_groups'] += 1
        stats['group_results'].append(group_result)

        # 每组完成后立即保存（防止中途失败丢失数据）
        with open(GRPO_TRACE_PATH, 'w') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f'  💾 Saved\n')

        # API 限速
        time.sleep(1.0)

    # 最终统计
    scored_records = sum(
        1 for r in data
        if r['xai_interface']['deepseek_score'] is not None
    )

    print('=' * 56)
    print(f'✅ Done')
    print(f'   Groups scored:  {stats["scored_groups"]}')
    print(f'   Groups skipped: {stats["skipped_groups"]}')
    print(f'   Records scored: {scored_records}/{len(data)}')

    # 保存报告
    stats['total_scored_records'] = scored_records
    with open(REPORT_PATH, 'w') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f'📊 Report saved: {REPORT_PATH}')

    # 打印 batch006 评分对比（Claude 分 vs 公式分）
    b6 = [r for r in data
          if r['batch'] == 'batch006'
          and r['xai_interface']['deepseek_score'] is not None]
    if b6:
        print(f'\nbatch006 score comparison (Claude vs formula):')
        print(f'  {"group":8} {"ep_key":12} {"claude":>8} {"c_rank":>6} '
              f'{"formula":>8} {"f_rank":>6}')
        print(f'  {"-"*56}')
        for r in sorted(b6, key=lambda x: (x['group_id'], x['ep_key'])):
            xi = r['xai_interface']
            print(f'  {r["group_id"]:8} {r["ep_key"]:12} '
                  f'{xi["deepseek_score"]:>8.3f} {xi["preference_rank"]:>6} '
                  f'{r["score"]:>8.3f} {r["rank"]:>6}')


if __name__ == '__main__':
    main()
