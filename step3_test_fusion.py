import torch
import torch.nn as nn

# 修正后的融合模块定义（添加 Flatten）
class ProgressiveCrossModalFusion(nn.Module):
    def __init__(self, vision_dim, text_dim, hidden_dim=512, output_dim=2048):
        super().__init__()
        self.vision_proj = nn.Linear(vision_dim, hidden_dim)
        self.text_proj = nn.Linear(text_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)

        self.cross_attn = nn.MultiheadAttention(hidden_dim, num_heads=8, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.fusion_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.norm3 = nn.LayerNorm(hidden_dim)

        # 修正：添加 Flatten
        self.weight_gate = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(hidden_dim, 3),
            nn.Softmax(dim=-1)
        )
        self.to_hidden = nn.Linear(hidden_dim, output_dim)

    def forward(self, vision_feat, text_feat):
        v = self.vision_proj(vision_feat)
        t = self.text_proj(text_feat)
        stage1 = self.norm1(v + t)

        attn_out, _ = self.cross_attn(stage1.unsqueeze(1), stage1.unsqueeze(1), stage1.unsqueeze(1))
        attn_out = attn_out.squeeze(1)
        stage2 = self.norm2(stage1 + attn_out)

        concat = torch.cat([stage1, stage2], dim=-1)
        mlp_out = self.fusion_mlp(concat)
        stage3 = self.norm3(stage2 + mlp_out)

        weights = self.weight_gate(stage3.unsqueeze(-1))  # (batch, 3)
        fused = (weights[:,0:1] * stage1 + weights[:,1:2] * stage2 + weights[:,2:3] * stage3)
        return self.to_hidden(fused)

# 测试
vision_dim = 768
text_dim = 512
output_dim = 2048

fusion = ProgressiveCrossModalFusion(vision_dim, text_dim, output_dim=output_dim)
fusion.eval()

vision_feat = torch.randn(2, vision_dim)
text_feat = torch.randn(2, text_dim)

with torch.no_grad():
    fused = fusion(vision_feat, text_feat)

print("融合特征形状:", fused.shape)  # 应为 (2, 2048)
if fused.shape == (2, output_dim):
    print("✅ 融合模块前向测试通过！")
else:
    print("❌ 维度错误！")