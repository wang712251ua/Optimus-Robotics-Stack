#!/usr/bin/env python3
"""
inspect_h5.py
=============
读取所有 batch 的 ppo_trace.h5，输出你和我都想知道的信息。

检查内容：
  1. 每个 batch 的 episode 数、帧数、成功率
  2. obs 88维每个字段的值域（min/max/mean）→ 确认归一化情况
  3. depth_sectors [64:69] 的值域 → 决定 World Model 输出层用 Sigmoid 还是 ReLU
  4. done/terminal 分布
  5. 跨 batch 的整体统计

用法：
  python inspect_h5.py --data-root ../data
  python inspect_h5.py --data-root ../data --verbose   # 打印每个 episode 的摘要
"""

import argparse
import glob
import os

import h5py
import numpy as np

# obs 字段切片（来自 gazebo_env.py _build_obs）
FIELDS = [
    ('gnn_features',      slice(0,  64)),
    ('depth_sectors',     slice(64, 69)),
    ('goal_relative',     slice(69, 72)),
    ('robot_state',       slice(72, 75)),
    ('tactile_embedding', slice(75, 79)),
    ('vla_intent',        slice(79, 88)),
]


def inspect_file(path: str, verbose: bool = False):
    """检查单个 h5 文件，返回统计字典。"""
    results = {
        'path':          path,
        'episodes':      0,
        'total_frames':  0,
        'done_frames':   0,
        'success_count': 0,
        'collision_count': 0,
        'timeout_count': 0,
        # 每个字段的 min/max/mean（跨所有帧）
        'field_stats':   {name: {'min': [], 'max': [], 'mean': []} for name, _ in FIELDS},
    }

    with h5py.File(path, 'r') as f:
        ep_keys = sorted(f.keys())
        results['episodes'] = len(ep_keys)

        for ep_key in ep_keys:
            grp    = f[ep_key]
            obs    = grp['obs'][:]      # (T, 88)
            done   = grp['done'][:]     # (T,)

            T = len(obs)
            results['total_frames'] += T
            results['done_frames']  += int(done.sum())

            terminal = grp.attrs.get('terminal', 'unknown')
            if terminal == 'success':
                results['success_count']   += 1
            elif terminal == 'collision':
                results['collision_count'] += 1
            else:
                results['timeout_count']   += 1

            # 字段统计（只取非终止帧，避免全零占位帧污染）
            valid_mask = ~done
            if valid_mask.sum() > 0:
                obs_valid = obs[valid_mask]
                for name, sl in FIELDS:
                    chunk = obs_valid[:, sl]
                    results['field_stats'][name]['min'].append(float(chunk.min()))
                    results['field_stats'][name]['max'].append(float(chunk.max()))
                    results['field_stats'][name]['mean'].append(float(chunk.mean()))

            if verbose:
                ep_return = grp.attrs.get('episode_return', float('nan'))
                ep_len    = grp.attrs.get('episode_length', T)
                print(f'    {ep_key}: T={T:4d} | terminal={terminal:9s} | '
                      f'return={ep_return:7.2f} | len={ep_len}')

    # 汇总字段统计
    for name, _ in FIELDS:
        s = results['field_stats'][name]
        if s['min']:
            s['global_min']  = round(float(np.min(s['min'])),  4)
            s['global_max']  = round(float(np.max(s['max'])),  4)
            s['global_mean'] = round(float(np.mean(s['mean'])), 4)
        else:
            s['global_min'] = s['global_max'] = s['global_mean'] = None

    return results


def print_report(all_results: list):
    print('\n' + '='*70)
    print('  H5 数据检查报告')
    print('='*70)

    # ── 每个 batch 概览 ──────────────────────────────────────────────────────
    print('\n【每个 Batch 概览】')
    total_eps = total_frames = total_success = total_collision = 0

    for r in all_results:
        batch_name = os.path.basename(os.path.dirname(r['path']))
        eps  = r['episodes']
        succ = r['success_count']
        coll = r['collision_count']
        tout = r['timeout_count']
        frames = r['total_frames']
        done_f = r['done_frames']
        sr = succ / eps * 100 if eps > 0 else 0

        print(f'  {batch_name}')
        print(f'    episodes : {eps}  (success={succ}, collision={coll}, timeout={tout})')
        print(f'    success率: {sr:.1f}%')
        print(f'    总帧数   : {frames}  (终止帧={done_f}, 有效帧={frames-done_f})')

        total_eps       += eps
        total_frames    += frames
        total_success   += succ
        total_collision += coll

    overall_sr = total_success / total_eps * 100 if total_eps > 0 else 0
    print(f'\n  ── 全局汇总 ──')
    print(f'  总 episodes : {total_eps}')
    print(f'  总帧数      : {total_frames}')
    print(f'  总成功率    : {overall_sr:.1f}%')

    # ── 字段值域（跨所有 batch 汇总）────────────────────────────────────────
    print('\n【obs 88维 字段值域（全 batch 汇总，只含有效帧）】')
    print(f'  {"字段名":<22} {"切片":<12} {"global_min":>12} {"global_max":>12} {"global_mean":>12}  归一化判断')
    print('  ' + '-'*78)

    # 合并所有 batch 的字段统计
    merged = {name: {'min': [], 'max': [], 'mean': []} for name, _ in FIELDS}
    for r in all_results:
        for name, _ in FIELDS:
            s = r['field_stats'][name]
            if s['min']:
                merged[name]['min'].extend(s['min'])
                merged[name]['max'].extend(s['max'])
                merged[name]['mean'].extend(s['mean'])

    for name, sl in FIELDS:
        s = merged[name]
        if not s['min']:
            print(f'  {name:<22} {str(sl):<12}  (无数据)')
            continue
        gmin  = float(np.min(s['min']))
        gmax  = float(np.max(s['max']))
        gmean = float(np.mean(s['mean']))

        # 归一化判断
        if name == 'vla_intent':
            note = '✅ 全零（VLA封存，设计如此）'
        elif -0.1 <= gmin and gmax <= 1.1:
            note = '✅ 归一化 [0,1] 范围内'
        elif -1.1 <= gmin and gmax <= 1.1:
            note = '✅ 归一化 [-1,1] 范围内'
        elif -2.1 <= gmin and gmax <= 2.1:
            note = '⚠️  范围 [-2,2]，略超标准归一化'
        else:
            note = f'❌ 未归一化，范围异常'

        print(f'  {name:<22} [{sl.start}:{sl.stop}]{"":>4} '
              f'{gmin:>12.4f} {gmax:>12.4f} {gmean:>12.4f}  {note}')

    # ── depth_sectors 专项（World Model 预测目标）───────────────────────────
    print('\n【depth_sectors 专项分析（World Model 输出层决策依据）】')
    ds = merged['depth_sectors']
    if ds['min']:
        dmin  = float(np.min(ds['min']))
        dmax  = float(np.max(ds['max']))
        dmean = float(np.mean(ds['mean']))
        print(f'  global_min  = {dmin:.4f}')
        print(f'  global_max  = {dmax:.4f}')
        print(f'  global_mean = {dmean:.4f}')
        print()
        if dmin >= -0.05 and dmax <= 1.05:
            print('  → 结论：depth 在 [0,1]，World Model 输出层使用 Sigmoid ✅')
        elif dmin >= -0.05 and dmax <= 2.05:
            print('  → 结论：depth 最大值超过 1，建议把 Sigmoid 换成 ReLU ⚠️')
            print('           在 world_model_simple.py 第 44 行改为 nn.ReLU()')
        else:
            print(f'  → 结论：depth 范围 [{dmin:.2f}, {dmax:.2f}]，需要人工确认归一化方式 ❌')

    # ── obs 维度确认 ─────────────────────────────────────────────────────────
    print('\n【obs 维度说明】')
    print('  obs 实际存储 = 88维（gazebo_env.py OBS_DIM=88）')
    print('  vla_intent [79:88] 全零（VLA在本 Phase 封存，是设计决策不是数据问题）')
    print('  World Model 输入 = obs(88) + action(2) = 90维')
    print('  World Model 预测目标 = depth_sectors [64:69] = 5维')

    print('\n' + '='*70)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', type=str, default='../data',
                   help='包含 batch*/ppo_trace.h5 的根目录')
    p.add_argument('--verbose', action='store_true',
                   help='打印每个 episode 的详细摘要')
    args = p.parse_args()

    pattern = os.path.join(args.data_root, 'batch*', 'ppo_trace.h5')
    paths   = sorted(glob.glob(pattern))
    if not paths:
        single = os.path.join(args.data_root, 'ppo_trace.h5')
        if os.path.exists(single):
            paths = [single]

    if not paths:
        print(f'❌ 在 {args.data_root} 下找不到任何 ppo_trace.h5')
        return

    print(f'找到 {len(paths)} 个 h5 文件，开始检查...')
    all_results = []
    for path in paths:
        batch_name = os.path.basename(os.path.dirname(path))
        print(f'  读取 {batch_name}...', end=' ', flush=True)
        r = inspect_file(path, verbose=args.verbose)
        all_results.append(r)
        print(f'ok ({r["episodes"]} eps, {r["total_frames"]} frames)')

    print_report(all_results)


if __name__ == '__main__':
    main()
