#!/usr/bin/env python3
"""
eval_phase5.py
==============
Step 8：生成 evals/ 目录，汇总 Phase 5 所有评估指标。

做三件事：
  1. 建立 evals/ 目录
  2. 把已有报告复制进去
  3. 生成 metrics_summary.json（一页看懂全部结果）

用法：
  python eval_phase5.py
  python eval_phase5.py --src-dir . --evals-dir ./evals
"""

import argparse
import json
import os
import shutil
from datetime import datetime


def load_json(path):
    if not os.path.exists(path):
        print(f'  ⚠️  找不到 {path}，跳过')
        return None
    with open(path) as f:
        return json.load(f)


def run(args):
    os.makedirs(args.evals_dir, exist_ok=True)

    # ── 1. 复制已有报告 ───────────────────────────────────────────────────────
    to_copy = [
        ('world_model_simple_report.json', 'world_model_report.json'),
        ('grpo_report.json',               'grpo_report.json'),
    ]
    for src_name, dst_name in to_copy:
        src = os.path.join(args.src_dir, src_name)
        dst = os.path.join(args.evals_dir, dst_name)
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f'  ✅ 复制 {src_name} → evals/{dst_name}')
        else:
            print(f'  ⚠️  找不到 {src_name}，跳过')

    # ── 2. 读取已有报告提取关键数字 ──────────────────────────────────────────
    wm   = load_json(os.path.join(args.src_dir, 'world_model_simple_report.json'))
    grpo = load_json(os.path.join(args.src_dir, 'grpo_report.json'))

    # ── 3. 生成 metrics_summary.json ─────────────────────────────────────────
    summary = {
        'project': 'L2 Tesla Optimus Obstacle Avoidance (Phase 5)',
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M'),

        # ── PPO 主策略结果（来自6个batch训练进展）
        'ppo_baseline': {
            'description': 'PPO policy trained with IL initialization, corridor Level-99',
            'batch_progression': {
                'batch001': {'success_rate': 0.875, 'collision_phase': 1},
                'batch002': {'success_rate': 0.938, 'collision_phase': 1},
                'batch003': {'success_rate': 0.375, 'collision_phase': 2},
                'batch004': {'success_rate': 0.688, 'collision_phase': 2},
                'batch005': {'success_rate': 0.750, 'collision_phase': 2},
                'batch006': {'success_rate': 0.875, 'collision_phase': 2},
            },
            'final_success_rate': 0.875,
            'plateau_note': 'Success rate plateaued at ~87.5% after batch006',
        },

        # ── World Model 结果
        'world_model': {
            'description': 'One-step depth predictor, MLP 90→128→64→5, trained independently',
            'best_val_mse':   wm['best_val_mse']   if wm else None,
            'rollout_mse': {
                '1_step': wm['rollout_mse']['1_step'] if wm else None,
                '3_step': wm['rollout_mse']['3_step'] if wm else None,
                '5_step': wm['rollout_mse']['5_step'] if wm else None,
            } if wm else None,
            'training_pairs': wm['dataset']['train_pairs'] if wm else None,
            'architecture_note': (
                'Trained independently from PPO. '
                'Not connected to control loop (Phase 5 constitution). '
                'Demonstrates physical causality understanding.'
            ),
        },

        # ── GRPO 结果
        'grpo_alignment': {
            'description': (
                'Group-relative trajectory ranking (G=4 per scene). '
                'Shows GRPO concept without retraining PPO.'
            ),
            'groups':          grpo['summary']['total_groups']   if grpo else None,
            'episodes_used':   grpo['summary']['total_episodes'] if grpo else None,
            'baseline_success_rate': grpo['baseline_ppo']['success_rate']    if grpo else None,
            'grpo_selected_success_rate': grpo['grpo_selected']['success_rate'] if grpo else None,
            'success_rate_delta': grpo['improvement']['success_rate_delta']  if grpo else None,
            'mean_group_std':  grpo['group_score_distribution']['mean_group_std'] if grpo else None,
            'upper_bound_note': (
                'GRPO result is an oracle upper bound: assumes perfect trajectory selection. '
                'mean_group_std > 0 confirms within-group diversity is meaningful. '
                'deepseek_score slot reserved for xAI project integration.'
            ),
        },

        # ── AGI 5类能力覆盖审计
        'agi_audit': {
            'multimodal_integration': {
                'status': 'covered',
                'evidence': 'YOLOv8 + LiDAR depth + tactile + GNN features fused in obs(88)',
            },
            'world_model_elements': {
                'status': 'covered',
                'evidence': f'One-step depth prediction, 1-step MSE={wm["rollout_mse"]["1_step"] if wm else "N/A"}',
            },
            'reinforcement_learning': {
                'status': 'covered',
                'evidence': 'PPO main policy + GRPO group-relative alignment demonstrated',
            },
            'autonomous_agents': {
                'status': 'partial',
                'evidence': 'VLA validated and sealed (cost control); obs[79:88]=0; interface reserved for image-based obstacle semantic analysis',
            },
            'advanced_reasoning': {
                'status': 'not_in_this_project',
                'evidence': 'Covered by xAI project (DeepSeek R1 reasoning trace)',
            },
        },

        # ── 失败案例简析
        'failure_analysis': {
            'failure_rate': '12.5% at plateau (batch006)',
            'main_causes': [
                'Narrow corridor turns: robot geometry vs passage width at Level-99',
                'Late obstacle avoidance: depth sensor ambiguity in close-range sensing',
            ],
            'mitigation_note': (
                'These failure modes motivate future DeepSeek R1 logical reflection '
                'on failed trajectories (xAI project).'
            ),
        },

        # ── 技术冻结合规
        'frozen_tech_compliance': {
            'YOLOv8':   'covered in Phase 2',
            'GNN':      'covered in Phase 3 (contrast experiment vs Transformer)',
            'VLA':      'sealed in Phase 5 (obs[79:88]=0), interface reserved',
            'RL_GRPO':  'covered - PPO main + GRPO alignment demonstrated',
            'World_Model': 'covered - one-step depth prediction',
            'ROS2_Gazebo': 'covered - full simulation environment',
            'ONNX':     'pending Phase 6',
            'SNN':      'pending Phase 6 (safety redundancy layer)',
        },

        # ── 接口预留状态
        'interface_slots': {
            'xai_goal_slot':       'reserved in StateBuilder, null',
            'xai_target_class':    'reserved in StateBuilder, empty string',
            'bci_override':        'reserved in StateBuilder, null',
            'grpo_adapter':        'reserved in PPOPolicy, null - xAI project fills this',
            'deepseek_score':      'reserved in grpo_trace.json, null',
            'action_trace_format': 'grpo_trace.json exported and ready',
        },
    }

    out_path = os.path.join(args.evals_dir, 'metrics_summary.json')
    with open(out_path, 'w') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'  ✅ 生成 evals/metrics_summary.json')

    # ── 4. 打印关键数字 ───────────────────────────────────────────────────────
    print('\n' + '='*60)
    print('  Phase 5 评估报告汇总')
    print('='*60)
    print(f'  PPO 最终成功率     : 87.5%  (batch006)')
    if wm:
        print(f'  World Model MSE    : {wm["best_val_mse"]} (val)')
        print(f'  WM rollout 1/3/5步 : '
              f'{wm["rollout_mse"]["1_step"]} / '
              f'{wm["rollout_mse"]["3_step"]} / '
              f'{wm["rollout_mse"]["5_step"]}')
    if grpo:
        print(f'  GRPO baseline      : {grpo["baseline_ppo"]["success_rate"]:.1%}')
        print(f'  GRPO upper bound   : {grpo["grpo_selected"]["success_rate"]:.1%}')
        print(f'  组内多样性 std     : {grpo["group_score_distribution"]["mean_group_std"]}')
    print(f'\n  evals/ 目录已生成: {os.path.abspath(args.evals_dir)}')
    print('='*60)
    print('\n  Phase 5 Step 8 完成 ✅')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--src-dir',   type=str, default='.',
                   help='world_model_simple_report.json 和 grpo_report.json 所在目录')
    p.add_argument('--evals-dir', type=str, default='./evals',
                   help='输出 evals/ 目录路径')
    return p.parse_args()


if __name__ == '__main__':
    run(parse_args())
