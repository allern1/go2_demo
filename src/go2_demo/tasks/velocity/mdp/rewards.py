# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Reward terms for the velocity-tracking locomotion environments."""
"""
feet_lateral_distance_l2 — 左右脚横向开裆惩罚

feet_air_time — 通用足腾空奖励（落地结算）

feet_air_time_positive_biped — 双足专用腾空奖励，强调单支撑

feet_flight — 惩罚全部脚同时离地（双脚腾空 / 跳）

feet_air_time_variance — 惩罚各脚腾空、支撑时长不一致

feet_slide — 惩罚足端滑动

track_lin_vel_xy_yaw_frame_exp — 指数型 xy 速度跟踪奖励（对齐机器人航向）

track_ang_vel_z_world_exp — 指数型 yaw 角速度跟踪奖励

stand_still_joint_deviation_l1 — 静止时惩罚关节偏离默认姿态（L1）

sole_edge_distances — 计算鞋底边角悬空距离（工具函数）

feet_support_edge_distance — 惩罚支撑脚鞋底悬空太多

stance_knee_flexion_l2 — 支撑相、平坦地形下惩罚膝盖过度弯曲

walking_yaw_momentum_l2 — 惩罚行走时质心偏航角动量，转向时自动放松
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.envs import mdp
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse, yaw_quat
from isaaclab.utils.warp import raycast_mesh
from isaaclab.utils.math import wrap_to_pi

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor

# 惩罚左右两只脚在机器人自身偏航坐标系下横向（y 方向）间距和目标宽度的偏差；只管左右开裆宽度，不管前后步长、高度；脚交叉时横向距离会变负。
def feet_lateral_distance_l2(env: ManagerBasedRLEnv, target_distance: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize squared error from the desired signed lateral foot separation [m^2].

    ``asset_cfg`` must select exactly two feet in left-to-right order. Separation is measured
    in the root's yaw frame against ``target_distance`` [m], leaving forward stride and
    terrain-dependent foot heights unconstrained. Crossed feet have negative separation.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    foot_pos = asset.data.body_link_pos_w.torch[:, asset_cfg.body_ids, :]  # body_link_pos_w 是这一个 articulation 里面每一个刚体（link）的 actor frame 位置，不是只等于 base，body_link_pos_w：shape [num_envs, num_bodies, 3]
    if foot_pos.shape[1] != 2:  # 它只用来算一对左右脚的横向距离
        raise RuntimeError("'feet_lateral_distance_l2' requires exactly two feet in left-to-right order.")
    """
    用 q 的逆（共轭，单位四元数）旋转向量，也就是把在 q 坐标系下表达的世界向量，变换回 q 的局部坐标系；文档里常用注释：world → local。
    q：纯 yaw 四元数（去掉 roll/pitch）
    v：世界坐标系下左足 − 右足 的三维相对向量
    同一个相对向量，现在表达在【只保留机器人航向的局部坐标系】里
    separation[:, 0]：机器人局部 x（前后）分量
    separation[:, 1]：机器人局部 y（横向）分量
    separation[:, 2]：z 高度分量
    """
    separation = quat_apply_inverse(yaw_quat(asset.data.root_quat_w.torch), foot_pos[:, 0] - foot_pos[:, 1]) # 世界坐标系下，左足 − 右足 的向量，shape [num_envs, 3]
    return torch.square(separation[:, 1] - target_distance) # 在机器人航向局部坐标系下，左足位置 − 右足位置 的横向（y 方向）分量。

# 用来鼓励有效的摆动、抑制小碎步、粘脚。：脚落地瞬间，结算上一段腾空时长；腾空超过阈值给正奖励、太短给负奖励；没有速度指令时直接关掉这个奖励，鼓励机器人按指令迈开步子、避免原地乱抖抬脚刷奖励。
def feet_air_time(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, threshold: float
) -> torch.Tensor:
    """Reward long steps taken by the feet using L2-kernel.

    This function rewards the agent for taking steps that are longer than a threshold. This helps ensure
    that the robot lifts its feet off the ground and takes steps. The reward is computed as the sum of
    the time for which the feet are in the air.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]  # 拿到接触传感器（足端接触力传感器），用来判断脚有没有踩在地上。
    # compute the reward, isaaclab3.x开始，用一个warp包装了一下返回，所以需要 .torch 才能拿到 tensor
    first_contact = contact_sensor.compute_first_contact(env.step_dt).torch[:, sensor_cfg.body_ids]  # 当前这次接触是 dt 内建立的, 捕捉的是“落地并保持”的那个瞬间, [窗口起点 ──── 腾空 ──── t0(落地) ──── 步末(仍接触)], current_contact_time < env.step_dt,   current_contact_time 是 ContactSensorData 的一个属性，它表示“从最近一次接触建立开始，到目前为止，已经持续接触了多久”    它的数据形状是 (N, B)：N：传感器（或环境）的数量 B：每个传感器所监测的刚体数量。
    last_air_time = contact_sensor.data.last_air_time.torch[:, sensor_cfg.body_ids]                  # 这只脚上一段腾空持续了多久（从离地到刚刚落地的总时长）
    """
    只有 “刚好落地那一刻” 才结算这次腾空奖励：
    如果本次腾空时间 last_air_time > threshold：拿到正的奖励增量；
    如果腾空时间不够阈值：last_air_time − threshold < 0，这一项就是负的；
    没有在这一步落地的脚：first_contact=False，不参与结算；
    所有足求和，得到每个环境的奖励。

    last_air_time 不是“这一步的新信息”，它是“上一次腾空”的历史记录，而且会一直保留到下一次落地。如果不加 first_contact 掩码，同一个数值会被重复结算、或者用到过期的旧值
    """
    reward = torch.sum((last_air_time - threshold) * first_contact, dim=1)
    # no reward for zero command
    # 当速度命令的水平分量模长 ≤ 0.1 时，把整条 feet_air_time 奖励清零，避免“没让你走却因为乱抬脚拿奖励”。只取前两维 (vx, vy)，丢掉 ωz。因为“有没有要求走”看的是水平线速度，纯转向命令不算“要求迈步”。
    reward *= torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1  # torch.linalg.norm 是 PyTorch 求范数的函数，最常用就是求向量长度（模长）
    return reward


def feet_air_time_positive_biped(  # 使用 L2 形式（这里本质是阈值型奖励）奖励足的跨步腾空时长
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float,
    sensor_cfg: SceneEntityCfg,
    overstay_scale: float = 0.0,
) -> torch.Tensor:
    """Reward long steps taken by the feet for bipeds.

    This function rewards the agent for taking steps up to a specified threshold and also keep one foot at
    a time in the air.

    A positive ``overstay_scale`` subtracts the total ongoing air time beyond ``threshold``.
    This cost also applies during double flight and can make the reward negative. Its default
    of zero preserves the positive-only reward.

    If the commands are small (i.e. the agent is not supposed to take a step), then the reward is zero.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]   # 拿到接触传感器（足端接触力传感器），用来判断脚有没有踩在地上。
    # compute the reward
    air_time = contact_sensor.data.current_air_time.torch[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time.torch[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    if overstay_scale > 0.0:
        reward -= overstay_scale * (air_time - threshold).clamp(min=0.0).sum(dim=1)
    # no reward for zero command
    reward *= torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward


def feet_flight(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize simultaneous flight of all selected feet.

    Unlike swing-duration rewards, this term also penalizes hopping in place. The contact
    sensor must track air time, and ``sensor_cfg`` must select the robot's feet.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time.torch[:, sensor_cfg.body_ids]
    return torch.all(air_time > 0.0, dim=1).float()


def feet_air_time_variance(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, max_time: float = 0.5
) -> torch.Tensor:
    """Penalize an uneven swing/stance split between the feet.

    The penalty is the variance across feet of the last completed swing and stance durations [s],
    each clipped at ``max_time`` [s], and is zero for near-zero commands.

    Raises:
        RuntimeError: If ``sensor_cfg`` resolves to fewer than two bodies, where :func:`torch.var`
            would return ``nan``.
    """
    # extract the used quantities (to enable type-hinting)
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    # compute the penalty
    last_air_time = contact_sensor.data.last_air_time.torch[:, sensor_cfg.body_ids]
    last_contact_time = contact_sensor.data.last_contact_time.torch[:, sensor_cfg.body_ids]
    # ``body_ids`` may be a slice, so count the bodies the selection actually resolved to
    num_feet = last_air_time.shape[1]
    if num_feet < 2:
        raise RuntimeError(
            f"'feet_air_time_variance' needs at least two bodies to take a variance across feet, but"
            f" '{sensor_cfg.name}' resolved to {num_feet}. Widen 'body_names' on its 'sensor_cfg' to"
            " cover every foot."
        )
    penalty = torch.var(torch.clip(last_air_time, max=max_time), dim=1) + torch.var(
        torch.clip(last_contact_time, max=max_time), dim=1
    )
    # no penalty for zero command
    penalty *= torch.linalg.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return penalty


def feet_slide(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Penalize feet sliding.

    This function penalizes the agent for sliding its feet on the ground. The reward is computed as the
    norm of the linear velocity of the feet multiplied by a binary contact sensor. This ensures that the
    agent is penalized only when the feet are in contact with the ground.
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    contacts = (
        contact_sensor.data.net_normal_forces_w_history.torch[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0]
        > 1.0
    )
    body_vel = asset.data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2]
    return torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)


def track_lin_vel_xy_yaw_frame_exp(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of linear velocity commands (xy axes) in the gravity-aligned robot frame with an exp kernel."""
    asset: Articulation = env.scene[asset_cfg.name]
    vel_yaw = quat_apply_inverse(yaw_quat(asset.data.root_quat_w.torch), asset.data.root_lin_vel_w.torch[:, :3])
    lin_vel_error = torch.sum(
        torch.square(env.command_manager.get_command(command_name)[:, :2] - vel_yaw[:, :2]), dim=1
    )
    return torch.exp(-lin_vel_error / std**2)


def track_ang_vel_z_world_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Reward tracking of angular velocity commands (yaw) in world frame using exponential kernel."""
    asset: Articulation = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(
        env.command_manager.get_command(command_name)[:, 2] - asset.data.root_ang_vel_w.torch[:, 2]
    )
    return torch.exp(-ang_vel_error / std**2)


def stand_still_joint_deviation_l1(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float = 0.06,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize offsets from the default joint positions when the command is very small."""
    command = env.command_manager.get_command(command_name)
    # Penalize motion when command is nearly zero.
    return mdp.joint_deviation_l1(env, asset_cfg) * (torch.linalg.norm(command[:, :2], dim=1) < command_threshold)


def sole_edge_distances(sole_points, mesh, height_tolerance=0.04, max_distance=0.25):
    """Estimate horizontal sole-corner overhang [m] beyond the supporting terrain plane."""
    starts = sole_points.clone()
    starts[..., 2] += 0.5
    directions = torch.zeros_like(starts)
    directions[..., 2] = -1.0
    hits, _, normals, _ = raycast_mesh(starts, directions, mesh, max_dist=2.0, return_normal=True)
    valid = torch.isfinite(hits).all(-1) & torch.isfinite(normals).all(-1)
    support = valid & ((hits[..., 2] - sole_points[..., 2]).abs() < height_tolerance) & (normals[..., 2] > 0.7)
    support_index = torch.where(support, hits[..., 2], -torch.inf).argmax(-1)
    gather = support_index[..., None, None].expand(*support_index.shape, 1, 3)
    anchor = torch.nan_to_num(hits.gather(-2, gather).squeeze(-2), posinf=0.0, neginf=0.0)
    normal = torch.nan_to_num(normals.gather(-2, gather).squeeze(-2), posinf=0.0, neginf=0.0)
    corner_indices = [0, 2, 6, 8]
    corners = sole_points[..., corner_indices, :]
    ground = hits[..., corner_indices, 2]
    plane_z = anchor[..., None, 2] - ((corners[..., :2] - anchor[..., None, :2]) * normal[..., None, :2]).sum(
        -1
    ) / normal[..., None, 2].clamp_min(0.7)
    outside = (plane_z - ground > height_tolerance) | ~valid[..., corner_indices]
    angles = torch.arange(16, device=sole_points.device, dtype=sole_points.dtype) * (2 * math.pi / 16)
    horizontal = torch.stack((angles.cos(), angles.sin(), torch.zeros_like(angles)), -1)
    ray_start = corners.clone()
    ray_start[..., 2] = plane_z - 0.01
    ray_start = ray_start[..., None, :].expand(*corners.shape[:-1], 16, 3).contiguous()
    ray_direction = horizontal.expand_as(ray_start).contiguous()
    _, distances, _, _ = raycast_mesh(
        ray_start.reshape(-1, 16, 3),
        ray_direction.reshape(-1, 16, 3),
        mesh,
        max_dist=max_distance,
        return_distance=True,
    )
    distance = distances.amin(-1).reshape(*corners.shape[:-1]).clamp_max(max_distance)
    return torch.where(support.any(-1)[..., None], torch.where(outside, distance, 0.0), max_distance)


def feet_support_edge_distance(env, sensor_cfg, asset_cfg, sole_size, sole_offset) -> torch.Tensor:
    """Penalize mean corner overhang [m] for feet carrying more than 20 N."""
    robot = env.scene[asset_cfg.name]
    sensor = env.scene[sensor_cfg.name]
    positions = robot.data.body_pos_w.torch[:, asset_cfg.body_ids]
    quaternions = robot.data.body_quat_w.torch[:, asset_cfg.body_ids]
    xy = torch.cartesian_prod(
        torch.linspace(-0.5, 0.5, 3, device=env.device), torch.linspace(-0.5, 0.5, 3, device=env.device)
    )
    points = torch.cat((xy, torch.full_like(xy[:, :1], -0.5)), -1)
    points = points * torch.tensor(sole_size, device=env.device) + torch.tensor(sole_offset, device=env.device)
    points = points.expand(*positions.shape[:-1], 9, 3)
    points = quat_apply(quaternions[..., None, :].expand(*points.shape[:-1], 4), points) + positions[..., None, :]
    scanner = env.scene["height_scanner"]
    key = (scanner.cfg.mesh_prim_paths[0], scanner.device)
    if key not in scanner.meshes:
        from isaaclab.sensors.ray_caster.base_ray_caster import BaseRayCaster

        BaseRayCaster._initialize_warp_meshes(scanner)
    mesh = scanner.meshes[key]
    distance = sole_edge_distances(points, mesh).mean(-1)
    contact = sensor.data.net_forces_w.torch[:, sensor_cfg.body_ids].norm(dim=-1) > 20.0
    return (distance * contact).sum(-1)


def stance_knee_flexion_l2(  # 在支撑相（stance）、并且局部地形比较平坦时，惩罚膝盖弯得太厉害；摆动相不惩罚；地形起伏大 / 采样点不足时惩罚减弱或关闭；静止时可以单独设置阈值和缩放系数。
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    terrain_cfg: SceneEntityCfg | None,
    max_flexion: float = 0.35,
    contact_delay: float = 0.08,
    terrain_radius: float = 0.35,
    relief_range: tuple[float, float] = (0.02, 0.12),
    standing_scale: float = 0.0,
    standing_max_flexion: float | None = None,
) -> torch.Tensor:
    """Penalize excessive knee flexion during established stance on locally level ground.

    Knee joints and contact bodies must be ordered identically. ``max_flexion`` [rad]
    leaves a soft knee; ``contact_delay`` [s] allows landing absorption. Terrain relief
    within ``terrain_radius`` [m] fades the penalty between ``relief_range`` [m].
    Fewer than three valid local hits disables it. Swing knees remain unconstrained.
    ``standing_scale`` applies a fraction of this cost when translation and yaw commands are small.
    ``standing_max_flexion`` optionally sets a separate threshold [rad] for these commands.
    """
    asset = env.scene[asset_cfg.name]
    contact_time = env.scene[sensor_cfg.name].data.current_contact_time.torch[:, sensor_cfg.body_ids]
    stance = contact_time > contact_delay
    flexion = asset.data.joint_pos.torch[:, asset_cfg.joint_ids]
    command = env.command_manager.get_command(command_name)
    walking = command[:, :2].norm(dim=1) > 0.1
    stationary = (command[:, :2].norm(dim=1) < 0.1) & (command[:, 2].abs() < 0.15)
    threshold = max_flexion
    if standing_max_flexion is not None:
        threshold = torch.where(stationary, standing_max_flexion, max_flexion).unsqueeze(1)
    cost = (torch.clamp(flexion - threshold, min=0.0).square() * stance).sum(dim=1)
    cost = cost / stance.sum(dim=1).clamp(min=1)

    terrain_weight = 1.0
    if terrain_cfg is not None:
        hits = env.scene[terrain_cfg.name].data.ray_hits_w.torch
        distance = (hits[..., :2] - asset.data.root_pos_w.torch[:, None, :2]).square().sum(dim=-1)
        valid = torch.isfinite(hits).all(dim=-1) & (distance <= terrain_radius**2)
        highest = torch.where(valid, hits[..., 2], -torch.inf).amax(dim=1)
        lowest = torch.where(valid, hits[..., 2], torch.inf).amin(dim=1)
        relief = highest - lowest
        terrain_weight = ((relief_range[1] - relief) / (relief_range[1] - relief_range[0])).clamp(0.0, 1.0)
        terrain_weight = torch.where(valid.sum(dim=1) >= 3, terrain_weight, 0.0)
    return cost * terrain_weight * torch.where(stationary, standing_scale, walking.float())


def walking_yaw_momentum_l2(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    turn_std: float = 0.3,
) -> torch.Tensor:
    """Penalize whole-body centroidal yaw momentum during walking.

    Returns squared momentum [kg^2 m^4/s^2], including orbital and spin components.
    Body inertias are expressed about each COM in the body link frame.
    Current masses and inertias include dynamics randomization.
    ``turn_std`` [rad/s] attenuates the penalty during commanded turns, allowing
    heading control to generate angular momentum. All bodies contribute.
    """
    data = env.scene[asset_cfg.name].data
    mass = data.body_mass.torch.unsqueeze(-1)
    pos = data.body_com_pos_w.torch
    vel = data.body_com_lin_vel_w.torch
    total_mass = mass.sum(dim=1, keepdim=True)
    com = (mass * pos).sum(dim=1, keepdim=True) / total_mass
    com_vel = (mass * vel).sum(dim=1, keepdim=True) / total_mass
    orbital = torch.cross(pos - com, mass * (vel - com_vel), dim=-1)

    quat = data.body_link_quat_w.torch
    omega_local = quat_apply_inverse(quat, data.body_com_ang_vel_w.torch)
    inertia = data.body_inertia.torch.reshape(*pos.shape[:2], 3, 3)
    spin_local = (inertia @ omega_local.unsqueeze(-1)).squeeze(-1)
    spin = quat_apply(quat, spin_local)
    momentum_z = (orbital + spin).sum(dim=1)[:, 2]
    command = env.command_manager.get_command(command_name)
    walking = command[:, :2].norm(dim=1) > 0.1
    turn_weight = torch.exp(-(command[:, 2] / turn_std).square())
    return momentum_z.square() * walking * turn_weight


"""
新增添的，主要是为了看看通过能量消耗的这个奖励项，能不能让机器人学会“迈开步子走”，而不是原地乱抖抬脚刷奖励。因为原地乱抖抬脚的动作，关节速度和关节力矩都很小，所以能量消耗也很小。
"""
def joint_pos_target_l2(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:  # 指定一个 target，惩罚关节偏离该固定值
    """Penalize joint position deviation from a target value."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_pos = wrap_to_pi(asset.data.joint_pos[:, asset_cfg.joint_ids])
    return torch.sum(torch.square(joint_pos - target), dim=1)


def energy_new_actual(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sigma_lin: float = 1000.0,
    sigma_ang: float = 500.0,
    clip_lin: float = 0.2,
    clip_ang: float = 0.2,
) -> torch.Tensor:
    """Energy regularization reward from joint mechanical power normalized by base speed."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_vel = asset.data.joint_vel
    joint_torque = asset.data.applied_torque
    energy = torch.sum(torch.abs(joint_vel * joint_torque), dim=1)

    base_lin_vel_x = asset.data.root_lin_vel_b[:, 0]
    base_ang_vel_z = asset.data.root_ang_vel_b[:, 2]
    denom = (
        sigma_lin * torch.clamp(torch.abs(base_lin_vel_x), min=clip_lin)
        + sigma_ang * torch.clamp(torch.abs(base_ang_vel_z), min=clip_ang)
    )
    return torch.exp(-energy / denom)


class action_smoothness_2(ManagerTermBase):
    """Penalize the second-order finite difference of policy actions."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._prev_prev_action = torch.zeros_like(env.action_manager.action)
        self._history_length = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        self._prev_prev_action[env_ids] = 0.0
        self._history_length[env_ids] = 0

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        second_difference = (
            env.action_manager.action
            - 2.0 * env.action_manager.prev_action
            + self._prev_prev_action
        )
        penalty = torch.sum(torch.square(second_difference), dim=1)
        valid_history = self._history_length >= 2

        self._prev_prev_action.copy_(env.action_manager.prev_action)
        self._history_length.add_(1).clamp_(max=2)

        return penalty * valid_history.float()


def feet_slip(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize foot horizontal velocity while the foot is in contact."""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: Articulation = env.scene[asset_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    feet_vel_xy = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    return torch.sum(contacts * torch.sum(torch.square(feet_vel_xy), dim=-1), dim=1)
