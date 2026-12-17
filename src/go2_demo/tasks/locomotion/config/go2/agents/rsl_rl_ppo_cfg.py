from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Go2 速度跟踪任务的 PPO 配置（专业级）。"""

    # ── 训练规模与节奏 ──────────────────────────────────────────────
    num_steps_per_env = 24          # 每次迭代每个环境采集 48 步
    max_iterations = 50_000         # 总迭代数
    save_interval = 200             # 每 200 次迭代保存一次 checkpoint

    experiment_name = "go2_velocity_tracking"

    # ── 观测分组：让 critic 使用独立的 CriticCfg ────────────────────
    # 如果你的环境侧 CriticCfg 与 PolicyCfg 完全相同（含噪声），
    # 也可以保持 ["policy"]；若 CriticCfg 去掉了噪声或加入了特权信息，
    # 则必须指向 "critic"，否则 CriticCfg 不会生效。
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}

    # ── Actor 网络 ──────────────────────────────────────────────────
    actor = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],          # Go2 标准策略结构
        activation="elu",                     # RSL-RL 中 locomotion 的默认激活
        obs_normalization=False,              # 观测噪声已在 env 侧添加，无需再归一化
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(
            init_std=1.0,                     # 初始探索标准差
            std_type="scalar",                # 标量 std，适合高维连续动作
        ),
    )

    # ── Critic 网络（关键修正：与 Actor 同量级）─────────────────────
    critic = RslRlMLPModelCfg(
        hidden_dims=[512, 256, 128],          # 原 [32, 32] 严重不足，现与 actor 对齐
        activation="elu",
        obs_normalization=False,
    )

    # ── PPO 算法超参数 ──────────────────────────────────────────────
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,                  # 价值损失权重
        use_clipped_value_loss=True,          # 裁剪价值损失，稳定 critic 更新
        clip_param=0.2,                       # 策略裁剪范围
        entropy_coef=0.005,                   # 适度熵正则，避免过早收敛
        num_learning_epochs=5,                # 每次迭代的优化 epoch 数
        num_mini_batches=4,                   # 每次迭代的 mini-batch 数
        learning_rate=1.0e-3,                 # 初始学习率
        schedule="adaptive",                  # 自适应 LR，根据 KL 动态调整
        gamma=0.99,                           # 折扣因子
        lam=0.95,                             # GAE λ
        desired_kl=0.01,                      # 自适应 LR 的目标 KL
        max_grad_norm=1.0,                    # 梯度裁剪阈值
        normalize_advantage_per_mini_batch=False,  # 在整个 rollout 上归一化优势
        use_mixed_precision=False,            # 如需进一步提速可设为 True（bfloat16）
    )