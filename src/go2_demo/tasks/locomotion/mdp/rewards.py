# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, RewardTermCfg, SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import wrap_to_pi

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def joint_pos_target_l2(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """惩罚关节位置相对目标值的偏差（L2 平方和）。

    说明：``wrap_to_pi`` 对 Go2 的关节限位（均在 ±π 内）是恒等变换，
    保留它是为了在目标接近 ±π 时仍能正确处理角度折叠。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos = wrap_to_pi(asset.data.joint_pos.torch[:, asset_cfg.joint_ids])
    return torch.sum(torch.square(joint_pos - target), dim=1)


def energy_new_actual(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sigma_lin: float = 1000.0,
    sigma_ang: float = 500.0,
    clip_lin: float = 0.2,
    clip_ang: float = 0.2,
) -> torch.Tensor:
    """能量正则奖励：以机体速度归一化的关节机械功率。

    返回 ``exp(-power / speed_term)``，其中：
      - ``power = Σ |joint_vel · joint_torque|``：瞬时机械功率，单位 W（瓦特）
      - ``speed_term = sigma_lin·|v_x| + sigma_ang·|ω_z|``：速度归一化项（带下限裁剪）

    两者比值量纲为力（N），可理解为"单位速度下的等效阻力"。
    分子分母中的 ``dt`` 会相互约掉，因此这里不显式乘 ``step_dt``。

    注意：``asset_cfg.joint_ids`` 决定参与功率求和的具体关节。
    Go2 只有 12 个腿部关节（无腰部），默认 ``SceneEntityCfg("robot")`` 即覆盖全部；
    若换成带额外关节的机器人，需显式传入 ``joint_names`` 过滤。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    joint_vel = asset.data.joint_vel.torch[:, asset_cfg.joint_ids]
    # Isaac Lab 3.x: ``asset.data.applied_torque`` is deprecated; use the actuator collection.
    joint_torque = asset.actuators.applied_effort.torch[:, asset_cfg.joint_ids]
    power = torch.sum(torch.abs(joint_vel * joint_torque), dim=1)

    base_lin_vel_x = asset.data.root_lin_vel_b.torch[:, 0]
    base_ang_vel_z = asset.data.root_ang_vel_b.torch[:, 2]
    speed_term = (
        sigma_lin * torch.clamp(torch.abs(base_lin_vel_x), min=clip_lin)
        + sigma_ang * torch.clamp(torch.abs(base_ang_vel_z), min=clip_ang)
    )
    return torch.exp(-power / speed_term)


class action_smoothness_2(ManagerTermBase):
    """惩罚策略动作的二阶有限差分（jerk，加加速度）。

    计算 ``a_t - 2·a_{t-1} + a_{t-2}`` 的平方 L2 范数。
    每次 reset 后的前两步返回 0，避免历史不足时引入虚假惩罚。
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._prev_prev_action = torch.zeros_like(env.action_manager.action)
        self._history_length = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._prev_prev_action[env_ids] = 0.0
        self._history_length[env_ids] = 0
        # ``ActionManager.reset`` already zeroes ``prev_action`` before the reward manager is reset.

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        # 二阶差分：a_t - 2·a_{t-1} + a_{t-2}
        second_difference = env.action_manager.action - 2.0 * env.action_manager.prev_action + self._prev_prev_action
        penalty = torch.sum(torch.square(second_difference), dim=1)
        # 只有历史长度 ≥ 2 时才计入惩罚，前两步返回 0
        valid_history = self._history_length >= 2

        # 更新历史：把 prev_action 挪到 prev_prev，并累加历史长度（上限 2）
        self._prev_prev_action.copy_(env.action_manager.prev_action)
        self._history_length.add_(1).clamp_(max=2)

        return torch.where(valid_history, penalty, torch.zeros_like(penalty))


def feet_slip(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """惩罚足端在接触地面时的水平滑动速度。

    重要：``sensor_cfg`` 与 ``asset_cfg`` 必须指定**相同的** ``body_names``
    （四只脚，例如 ``["FL_foot", "FR_foot", "RL_foot", "RR_foot"]``）。
    如果省略 ``body_names``，``SceneEntityCfg`` 会解析为全部 body，
    导致滑动惩罚被错误地作用到 base / 大腿 / 小腿上。

    参数：
      - ``sensor_cfg``：接触传感器（如 ``contact_forces``）及足端 body 名称
      - ``asset_cfg``：机器人实体及足端 body 名称（顺序必须与 sensor_cfg 一致）
    """
    contact_sensor = cast(ContactSensor, env.scene.sensors[sensor_cfg.name])
    asset: Articulation = env.scene[asset_cfg.name]

    # 取历史接触力的法向分量最大值，判断是否处于接触（阈值 1.0 N）
    normal_forces = contact_sensor.data.net_normal_forces_w_history
    if normal_forces is None:
        return torch.zeros(env.num_envs, device=env.device)
    contacts = (
        normal_forces.torch[:, :, sensor_cfg.body_ids, :]
        .norm(dim=-1)
        .max(dim=1)[0]
        > 1.0
    )
    # 取足端在世界坐标系下的水平速度（x, y）
    feet_vel_xy = asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2]

    # 对每只脚：接触时累加水平速度平方，再对四只脚求和
    return torch.sum(torch.sum(torch.square(feet_vel_xy), dim=-1) * contacts.float(), dim=1)
