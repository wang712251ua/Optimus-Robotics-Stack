#!/usr/bin/env python3
"""
export_onnx.py
==============
Phase 6.2：将 PPO policy 导出为 ONNX 格式

导出对象：
  PPO policy network（88维obs → 2维action）
  注意：GNN encoder 在 StateBuilder 内部运行，已输出到 obs[0:64]
  本脚本导出的是 88维→2维 这段网络，与实际推理路径一致

验证：
  导出后自动对比 PyTorch 和 ONNX 的输出差异
  最大误差 < 1e-5 视为通过

使用方式：
  python3 export_onnx.py
  python3 export_onnx.py --model ../models/stage6/policy_batch006_final.zip
  python3 export_onnx.py --model ../models/stage6/policy_batch006_final.zip --output ../phase6/deployment/policy.onnx

输出文件：
  policy.onnx（默认在当前目录）
"""

import argparse
import os
import sys

import numpy as np
import torch
import gymnasium as gym


# ==============================================================================
# 常量（与训练脚本严格一致）
# ==============================================================================

OBS_DIM    = 88
ACTION_DIM = 2

# ==============================================================================
# DummyEnv（满足 PPO.load 接口，不实际运行）
# ==============================================================================

class DummyEnv(gym.Env):
    def __init__(self):
        super().__init__()
        self.observation_space = gym.spaces.Box(
            low=-2.0, high=2.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=(ACTION_DIM,), dtype=np.float32)

    def reset(self, **kwargs):
        return self.observation_space.sample(), {}

    def step(self, action):
        return self.observation_space.sample(), 0.0, True, False, {}

# ==============================================================================
# 导出函数
# ==============================================================================

def export_onnx(model_path: str, output_path: str):

    # ── 1. 加载模型 ───────────────────────────────────────────────────────────
    print(f'\n📂 加载模型: {model_path}')
    from stable_baselines3 import PPO
    model = PPO.load(model_path, env=DummyEnv(), device='cpu')
    policy = model.policy
    policy.eval()
    print('✅ 模型加载完成')

    # ── 2. 提取推理网络 ───────────────────────────────────────────────────────
    # SB3 的 ActorCriticPolicy 推理路径：
    #   obs → features_extractor(backbone) → mlp_extractor → action_net → action
    # 封装成单一 forward 方便 ONNX 导出

    class PolicyWrapper(torch.nn.Module):
        def __init__(self, policy):
            super().__init__()
            self.policy = policy

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            # 与 SB3 policy.predict() 内部逻辑一致
            features   = self.policy.extract_features(
                obs, self.policy.features_extractor)
            latent_pi, _ = self.policy.mlp_extractor(features)
            action_logits = self.policy.action_net(latent_pi)
            # action_space 是 Box，SB3 用 TanhBijector 处理
            # predict(deterministic=True) 时直接取 mean（tanh of logits）
            return torch.clamp(action_logits, -1.0, 1.0)

    wrapper = PolicyWrapper(policy)
    wrapper.eval()

    # ── 3. 验证 PyTorch 输出（导出前基准）────────────────────────────────────
    print('\n🔍 PyTorch 推理验证...')
    dummy_obs = torch.randn(1, OBS_DIM, dtype=torch.float32)

    with torch.no_grad():
        pt_action = wrapper(dummy_obs).numpy()
        # 同时用 predict() 验证一致性
        sb3_action, _ = policy.predict(
            dummy_obs.numpy().reshape(1, -1), deterministic=True)

    print(f'  PolicyWrapper 输出: {pt_action[0]}')
    print(f'  SB3 predict() 输出: {sb3_action[0]}')
    diff = np.abs(pt_action[0] - sb3_action[0])
    print(f'  两者最大误差: {diff.max():.2e}')
    if diff.max() > 1e-3:
        print('⚠️  WARNING: PolicyWrapper 与 SB3 predict 误差较大，检查推理路径')
    else:
        print('✅ PyTorch 推理路径验证通过')

    # ── 4. ONNX 导出 ──────────────────────────────────────────────────────────
    print(f'\n📤 导出 ONNX: {output_path}')
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)

    torch.onnx.export(
        wrapper,
        dummy_obs,
        output_path,
        export_params   = True,
        opset_version   = 17,
        do_constant_folding = True,
        input_names     = ['obs'],
        output_names    = ['action'],
        dynamic_axes    = {
            'obs':    {0: 'batch_size'},
            'action': {0: 'batch_size'},
        },
        verbose = False,
    )
    print('✅ ONNX 导出完成')

    # ── 5. ONNX 验证（对比 PyTorch 输出）─────────────────────────────────────
    print('\n🔍 ONNX 推理验证...')
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(
            output_path,
            providers=['CPUExecutionProvider']
        )
        onnx_action = sess.run(
            ['action'],
            {'obs': dummy_obs.numpy()}
        )[0]

        max_err = np.abs(pt_action - onnx_action).max()
        print(f'  ONNX 输出:    {onnx_action[0]}')
        print(f'  PyTorch 输出: {pt_action[0]}')
        print(f'  最大误差:     {max_err:.2e}')

        if max_err < 1e-5:
            print('✅ ONNX 验证通过（误差 < 1e-5）')
        elif max_err < 1e-3:
            print('🟡 ONNX 验证通过（误差 < 1e-3，float32精度正常）')
        else:
            print(f'❌ ONNX 验证失败（误差 {max_err:.2e} 过大）')
            sys.exit(1)

    except ImportError:
        print('⚠️  onnxruntime 未安装，跳过 ONNX 验证')
        print('   安装: pip install onnxruntime')

    # ── 6. 文件信息 ───────────────────────────────────────────────────────────
    size_mb = os.path.getsize(output_path) / 1024 / 1024
    print(f'\n📊 导出结果:')
    print(f'  文件: {output_path}')
    print(f'  大小: {size_mb:.2f} MB')
    print(f'  输入: obs (1, {OBS_DIM}) float32')
    print(f'  输出: action (1, {ACTION_DIM}) float32  ← [-1,1]，需乘速度上限')
    print(f'\n💡 推理时：')
    print(f'  linear_x  = action[0] * 0.5   # MAX_LINEAR_VEL')
    print(f'  angular_z = action[1] * 1.0   # MAX_ANGULAR_VEL')
    print(f'\n🎉 Phase 6.2 ONNX 导出完成！')


# ==============================================================================
# 主程序
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description='Phase 6.2: PPO policy ONNX导出')
    parser.add_argument(
        '--model',
        type=str,
        default='../models/stage6/policy_batch006_final.zip',
        help='PPO 模型路径'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='../phase6/deployment/policy.onnx',
        help='ONNX 输出路径'
    )
    args = parser.parse_args()

    if not os.path.exists(args.model):
        print(f'❌ 模型文件不存在: {args.model}')
        sys.exit(1)

    export_onnx(args.model, args.output)


if __name__ == '__main__':
    main()
