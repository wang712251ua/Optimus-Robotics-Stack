#!/usr/bin/env python3
"""
grpo_simple.py
==============
Step 7：GRPO 简化版 —— 轨迹分组、评分、排序与对齐展示。

核心思想：
  PPO 学习绝对奖励；GRPO 在同一地图下比较4条轨迹的相对优劣，
  识别"更好的行为模式"，为后续 xAI/DeepSeek 对齐提供接口。

数据来源：ppo_trace_summary.json + ppo_trace.h5
产出：
  grpo_trace.json          ← 每条轨迹的 group_id / score / rank / advantage
  reward_patch_simple.yaml ← 高分轨迹的 action 统计（非侵入式）
  grpo_report.json         ← before/after 对比报告

分组规则（来自数据验证）：
  每个 batch 每个 scene_id 出现次数不一致：
    seed0    : 5次 → 取前4个，丢弃第5个
    其他seed : 4次 → 正常使用
    末尾不足4个的组 → 整组丢弃

架构红线（Phase 5 宪法）：
  - 不修改 PPO 权重
  - 不进入控制闭环
  - World Model 输出不进入评分
  - grpo_adapter 槽位保持 None（xAI 项目填入）
"""

import argparse
import glob
import json
import os

import h5py
import numpy as np
import yaml

# ==============================================================================
# 评分函数（ChatGPT 建议权重，让 return 参与排序而非被 success 完全盖住）
# ==============================================================================
W_SUCCESS    =  2.0
W_RETURN     =  1.0
W_COLLISION  = -1.0
W_LENGTH     = -0.2


def compute_score(success: bool, ep_return: float, collision: bool,
                  ep_length: int, return_min: float, return_max: float,
                  length_max: int) -> float:
    """
    组内评分。normalized_return 和 length_norm 都归一到 [0,1]，
    确保不同量级的字段不会互相压制。
    """
    # 归一化 return（用全局 min/max，避免组内 std=0 时除零）
    r_range = return_max - return_min
    norm_return = (ep_return - return_min) / r_range if r_range > 1e-6 else 0.5

    # 归一化 length（越短越好，归一化后取反）
    norm_length = ep_length / length_max if length_max > 0 else 0.5

    score = (W_SUCCESS   * float(success)
           + W_RETURN    * norm_return
           + W_COLLISION * float(collision)
           + W_LENGTH    * norm_length)
    return float(score)



# ==============================================================================
# 主流程
# ==============================================================================

def run(args):
    # ── 1. 读取所有 batch 的 summary ─────────────────────────────────────────
    summary_paths = sorted(glob.glob(
        os.path.join(args.data_root, 'batch*', 'ppo_trace_summary.json')))

    if not summary_paths:
        raise FileNotFoundError(f'找不到 ppo_trace_summary.json in {args.data_root}')

    all_episodes = []
    for path in summary_paths:
        batch_name = os.path.basename(os.path.dirname(path))
        with open(path) as f:
            eps = json.load(f)
        # 注入 batch 信息（分组时跨 batch 的 scene_id 不混组）
        for ep in eps:
            ep['batch'] = batch_name
            # scene_id 加上 batch 前缀，避免不同 batch 的 seed0 被合并
            ep['group_key'] = f"{batch_name}_{ep['scene_id']}"
        all_episodes.extend(eps)

    print(f'[GRPO] 读取 {len(summary_paths)} 个 batch，共 {len(all_episodes)} 个 episodes')

    # ── 2. 分组 ───────────────────────────────────────────────────────────────
    # 按 group_key 分组（batch 内分组，不跨 batch）
    from collections import defaultdict
    scene_buckets = defaultdict(list)
    for ep in all_episodes:
        scene_buckets[ep['group_key']].append(ep)

    groups = []
    discarded_log = []
    for key, eps in sorted(scene_buckets.items()):
        if len(eps) >= 4:
            groups.append(eps[:4])
            if len(eps) > 4:
                discarded_log.append(f'{key}: 取前4，丢弃{len(eps)-4}个')
        else:
            discarded_log.append(f'{key}: 只有{len(eps)}个，整组丢弃')

    print(f'[GRPO] 有效组数: {len(groups)}  |  丢弃情况:')
    for msg in discarded_log:
        print(f'         {msg}')

    # ── 3. 全局归一化基准（用全部有效 episode 的 return / length）────────────
    valid_eps   = [ep for g in groups for ep in g]
    all_returns = [ep['episode_return'] for ep in valid_eps]
    all_lengths = [ep['episode_length'] for ep in valid_eps]
    return_min, return_max = min(all_returns), max(all_returns)
    length_max  = max(all_lengths)

    # ── 4. 每组评分、排序、advantage ─────────────────────────────────────────
    grpo_trace  = []
    group_stats = []   # 用于 before/after 报告

    for g_idx, group in enumerate(groups):
        scores = []
        for ep in group:
            s = compute_score(
                success    = ep['success'],
                ep_return  = ep['episode_return'],
                collision  = ep['collision'],
                ep_length  = ep['episode_length'],
                return_min = return_min,
                return_max = return_max,
                length_max = length_max,
            )
            scores.append(s)

        scores_arr = np.array(scores)
        mean_s = float(scores_arr.mean())
        std_s  = float(scores_arr.std())
        eps_std = std_s if std_s > 1e-6 else 1e-6

        # rank: 1=最好, 4=最差
        order = np.argsort(-scores_arr)   # 降序索引
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(order) + 1)

        for i, ep in enumerate(group):
            advantage = float((scores_arr[i] - mean_s) / eps_std)
            grpo_trace.append({
                'group_id':     f'g{g_idx:04d}',
                'batch':        ep['batch'],
                'scene_id':     ep['scene_id'],
                'ep_key':       ep['ep_key'],
                'score':        round(scores[i], 4),
                'rank':         int(ranks[i]),
                'advantage':    round(advantage, 4),
                'episode_return':  round(ep['episode_return'], 4),
                'episode_length':  ep['episode_length'],
                'success':      ep['success'],
                'collision':    ep['collision'],
                # DeepSeek 接口预留（xAI 项目填入）
                'xai_interface': {
                    'deepseek_score':  None,
                    'preference_rank': None,
                    'reward_patch':    None,
                },
            })

        group_stats.append({
            'group_id': f'g{g_idx:04d}',
            'mean_score': round(mean_s, 4),
            'std_score':  round(std_s,  4),
            'best_ep':    group[int(order[0])]['ep_key'],
            'worst_ep':   group[int(order[-1])]['ep_key'],
            'success_count': sum(ep['success'] for ep in group),
        })

    # ── 5. 保存 grpo_trace.json ───────────────────────────────────────────────
    with open(args.output_trace, 'w') as f:
        json.dump(grpo_trace, f, indent=2)
    print(f'[GRPO] grpo_trace.json 已保存 ({len(grpo_trace)} 条记录)')

    # ── 6. reward_patch_simple.yaml（高分轨迹 action 统计）──────────────────
    # "高分" = rank 1 的轨迹；从 h5 里读取它们的 action
    top_ep_keys = {t['ep_key'] for t in grpo_trace if t['rank'] == 1}
    bot_ep_keys = {t['ep_key'] for t in grpo_trace if t['rank'] == 4}

    top_actions, bot_actions = [], []
    top_near_obs, bot_near_obs = [], []   # 靠近障碍物时（depth_min < 0.3）的 action

    h5_paths = sorted(glob.glob(
        os.path.join(args.data_root, 'batch*', 'ppo_trace.h5')))

    for h5_path in h5_paths:
        with h5py.File(h5_path, 'r') as f:
            for ep_key in f.keys():
                if ep_key not in top_ep_keys and ep_key not in bot_ep_keys:
                    continue
                obs    = f[ep_key]['obs'][:]      # (T, 88)
                action = f[ep_key]['action'][:]   # (T, 2)
                done   = f[ep_key]['done'][:]

                valid = ~done
                obs_v    = obs[valid]
                action_v = action[valid]

                # 靠近障碍物：depth_sectors 最小值 < 0.3
                depth_min = obs_v[:, 64:69].min(axis=1)
                near_mask = depth_min < 0.3

                if ep_key in top_ep_keys:
                    top_actions.append(action_v)
                    if near_mask.sum() > 0:
                        top_near_obs.append(action_v[near_mask])
                else:
                    bot_actions.append(action_v)
                    if near_mask.sum() > 0:
                        bot_near_obs.append(action_v[near_mask])

    def action_stats(action_list):
        if not action_list:
            return {}
        arr = np.concatenate(action_list, axis=0)
        return {
            'linear_x_mean':  round(float(arr[:, 0].mean()), 4),
            'linear_x_std':   round(float(arr[:, 0].std()),  4),
            'angular_z_mean': round(float(arr[:, 1].mean()), 4),
            'angular_z_std':  round(float(arr[:, 1].std()),  4),
            'n_frames':       int(len(arr)),
        }

    patch = {
        'description': (
            'Action statistics from top-ranked (rank=1) vs bottom-ranked (rank=4) trajectories. '
            'Used as non-invasive alignment reference. '
            'deepseek_score slot reserved for xAI project.'
        ),
        'scoring': {
            'formula': 'score = 2*success + 1*norm_return - 1*collision - 0.2*norm_length',
            'rationale': 'return participates in ranking to distinguish within same success/fail group',
        },
        'top_rank_actions':  action_stats(top_actions),
        'bottom_rank_actions': action_stats(bot_actions),
        'near_obstacle_actions': {
            'threshold': 'depth_min < 0.3 (normalized)',
            'top_rank':    action_stats(top_near_obs),
            'bottom_rank': action_stats(bot_near_obs),
        },
        'adapter_slot': {
            'status': 'inactive',
            'note':   'PPOPolicy.grpo_adapter=None; xAI project injects trained adapter here',
        },
    }

    with open(args.output_patch, 'w') as f:
        yaml.dump(patch, f, allow_unicode=True, sort_keys=False)
    print(f'[GRPO] reward_patch_simple.yaml 已保存')

    # ── 7. before/after 报告 ──────────────────────────────────────────────────
    all_scores   = [t['score']   for t in grpo_trace]
    all_ranks    = [t['rank']    for t in grpo_trace]
    all_success  = [t['success'] for t in grpo_trace]
    all_adv      = [t['advantage'] for t in grpo_trace]

    # "GRPO选择"= 每组取 rank=1 的轨迹（相当于 GRPO 重排序后的最优选择）
    grpo_selected = [t for t in grpo_trace if t['rank'] == 1]
    base_all      = grpo_trace   # baseline = 全部轨迹（PPO 原始分布）

    report = {
        'summary': {
            'total_groups':    len(groups),
            'total_episodes':  len(grpo_trace),
            'discarded_groups': len(discarded_log),
            'batches_used':    len(summary_paths),
        },
        'baseline_ppo': {
            'description': 'All trajectories (PPO original distribution)',
            'success_rate':     round(np.mean(all_success), 4),
            'mean_score':       round(np.mean(all_scores),  4),
            'std_score':        round(np.std(all_scores),   4),
            'mean_advantage':   round(np.mean(all_adv),     4),
            'top1_ratio':       round(sum(r == 1 for r in all_ranks) / len(all_ranks), 4),
        },
        'grpo_selected': {
            'description': 'Best trajectory per group (GRPO re-ranking selects rank=1)',
            'success_rate':   round(np.mean([t['success'] for t in grpo_selected]), 4),
            'mean_score':     round(np.mean([t['score']   for t in grpo_selected]), 4),
            'mean_advantage': round(np.mean([t['advantage'] for t in grpo_selected]), 4),
            'mean_return':    round(np.mean([t['episode_return'] for t in grpo_selected]), 4),
        },
        'improvement': {
            'success_rate_delta': round(
                np.mean([t['success'] for t in grpo_selected]) -
                np.mean(all_success), 4),
            'score_delta': round(
                np.mean([t['score'] for t in grpo_selected]) -
                np.mean(all_scores), 4),
            'interpretation': (
                'Upper bound estimate assuming perfect trajectory selection (oracle). '
                'GRPO re-ranking consistently identifies higher-quality behaviors within each group. '
                'Actual online improvement depends on xAI/DeepSeek scoring in xAI project.'
            ),
        },
        'group_score_distribution': {
            'mean_group_std':  round(float(np.mean([g['std_score'] for g in group_stats])), 4),
            'note': (
                'mean_group_std > 0 confirms within-group diversity exists, '
                'validating that GRPO ranking is meaningful (not all trajectories equal).'
            ),
        },
        'architecture_note': (
            'PPO remains the sole production-level policy. '
            'GRPO demonstrates relative preference alignment without modifying PPO weights. '
            'grpo_adapter slot reserved for xAI/DeepSeek integration.'
        ),
    }

    with open(args.output_report, 'w') as f:
        json.dump(report, f, indent=2)

    # ── 8. 打印关键结果 ───────────────────────────────────────────────────────
    print(f'\n[结果]')
    print(f'  有效组数          : {len(groups)}')
    print(f'  baseline 成功率   : {report["baseline_ppo"]["success_rate"]:.1%}')
    print(f'  GRPO选择 成功率   : {report["grpo_selected"]["success_rate"]:.1%}')
    print(f'  成功率提升        : {report["improvement"]["success_rate_delta"]:+.1%}')
    print(f'  score 提升        : {report["improvement"]["score_delta"]:+.4f}')
    print(f'  组内平均 std      : {report["group_score_distribution"]["mean_group_std"]:.4f}')
    print(f'  报告已保存: {args.output_report}')


# ==============================================================================
# CLI
# ==============================================================================

def parse_args():
    p = argparse.ArgumentParser(description='GRPO 简化版：轨迹分组评分与对齐展示')
    p.add_argument('--data-root',     type=str, default='../data/corridor')
    p.add_argument('--output-trace',  type=str, default='grpo_trace.json')
    p.add_argument('--output-patch',  type=str, default='reward_patch_simple.yaml')
    p.add_argument('--output-report', type=str, default='grpo_report.json')
    return p.parse_args()


if __name__ == '__main__':
    run(parse_args())
