import torch
import torch.nn as nn
import torch.nn.functional as F

OBS_DIM = 88
ACTION_DIM = 2
LINEAR_SCALE = 0.5
ANGULAR_SCALE = 1.0

class OptimusBackbone(nn.Module):
    def __init__(self, input_dim=OBS_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
    def forward(self, x):
        return self.net(x)

class OptimusPolicyNet(nn.Module):
    def __init__(self, input_dim=OBS_DIM):
        super().__init__()
        self.backbone = OptimusBackbone(input_dim)
        self.action_head = nn.Sequential(
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, ACTION_DIM), nn.Tanh(),
        )
        self.grpo_adapter = None
    def forward(self, obs):
        feat = self.backbone(obs)
        raw = self.action_head(feat)
        scale = torch.tensor([LINEAR_SCALE, ANGULAR_SCALE], dtype=raw.dtype, device=raw.device)
        action = raw * scale
        if self.grpo_adapter is not None:
            action = action + self.grpo_adapter(obs)
        return action
    def freeze_backbone(self):
        for p in self.backbone.parameters(): p.requires_grad = False
    def unfreeze_backbone(self):
        for p in self.backbone.parameters(): p.requires_grad = True

class OptimusValueNet(nn.Module):
    def __init__(self, input_dim=OBS_DIM):
        super().__init__()
        self.backbone = OptimusBackbone(input_dim)
        self.value_head = nn.Linear(128, 1)
    def forward(self, obs):
        return self.value_head(self.backbone(obs))

# 验证
actor = OptimusPolicyNet()
critic = OptimusValueNet()
dummy_obs = torch.randn(4, OBS_DIM)
dummy_expert = torch.tensor([[0.3, -0.1]] * 4)
action = actor(dummy_obs)
print(f"Actor  output shape : {action.shape}")
print(f"linear_x  range     : [{action[:,0].min():.3f}, {action[:,0].max():.3f}]  (limit ±{LINEAR_SCALE})")
print(f"angular_z range     : [{action[:,1].min():.3f}, {action[:,1].max():.3f}]  (limit ±{ANGULAR_SCALE})")
print(f"IL MSE loss         : {F.mse_loss(action, dummy_expert).item():.4f}")
print(f"Critic output shape : {critic(dummy_obs).shape}")
actor_p = sum(p.numel() for p in actor.parameters())
critic_p = sum(p.numel() for p in critic.parameters())
print(f"Actor  params       : {actor_p:,}")
print(f"Critic params       : {critic_p:,}")
actor.freeze_backbone()
print(f"Backbone frozen     : {sum(1 for p in actor.backbone.parameters() if not p.requires_grad)} params")
actor.unfreeze_backbone()
print("✅ 验证完成")
