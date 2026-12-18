"""Left-right symmetry transforms for Go2 PPO training."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["compute_symmetric_states"]

# 观测向量项的左右镜像符号（float 向量按 x/y/z 分量给符号）
_VECTOR_MIRROR_SIGNS = {
    "base_lin_vel": (1.0, -1.0, 1.0),
    "base_ang_vel": (-1.0, 1.0, -1.0),
    "projected_gravity": (1.0, -1.0, 1.0),
    "velocity_commands": (1.0, -1.0, -1.0),
}

# 当前 velocity 任务的 term 名是 joint_pos / joint_vel / actions / height_scan；
# 同时兼容旧别名，避免依赖具体命名。
_JOINT_TERMS = {
    "joint_pos",
    "joint_pos_rel",
    "joint_vel",
    "joint_vel_rel",
    "joint_effort",
    "actions",
    "last_action",
}
_HEIGHT_SCAN_TERMS = {"height_scan", "height_scanner"}


def _counterpart(name: str) -> str:
    """返回 Go2 关节名的左右镜像名，例如 FL_hip_joint -> FR_hip_joint。"""
    if len(name) < 3 or name[0] not in "FR" or name[1] not in "LR" or name[2] != "_":
        raise ValueError(f"Unsupported Go2 joint name for left-right mirroring: {name!r}")
    side = name[0] + ("R" if name[1] == "L" else "L")
    return side + name[2:]


def _joint_mapping(joint_names: tuple[str, ...]) -> tuple[list[int], list[float]]:
    """根据机器人实际 joint_names 顺序计算置换和符号，避免硬编码后端关节顺序。"""
    names = list(joint_names)
    perm: list[int] = []
    sign: list[float] = []
    for name in names:
        mirror_name = _counterpart(name)
        if mirror_name not in names:
            raise ValueError(f"Missing left-right counterpart {mirror_name!r} for Go2 joint {name!r}")
        perm.append(names.index(mirror_name))
        # Go2 左右腿的 hip 关节（hip abduction）镜像需要反号，thigh/calf 保持同号。
        sign.append(-1.0 if name.endswith("_hip_joint") else 1.0)
    return perm, sign


@torch.no_grad()
def compute_symmetric_states(
    env: ManagerBasedRLEnv,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Append a left-right mirrored copy of each observation and action.

    This encodes equivariance rather than a fixed gait: a mirrored robot state
    should produce the mirrored action, while the policy remains free to choose
    its timing and gait.
    """
    base_env = env.unwrapped
    joint_names = tuple(base_env.scene["robot"].joint_names)
    joint_perm, joint_sign = _joint_mapping(joint_names)

    if obs is not None:
        batch_size = obs.batch_size[0]
        obs_aug = obs.repeat(2)

        for group_name in obs.keys():
            group_obs = obs[group_name]
            obs_aug[group_name][:batch_size] = group_obs

            if group_name in base_env.observation_manager.active_terms:
                obs_aug[group_name][batch_size:] = _mirror_observation_group(
                    base_env, group_name, group_obs, joint_perm, joint_sign
                )
            else:
                obs_aug[group_name][batch_size:] = group_obs
    else:
        obs_aug = None

    if actions is not None:
        batch_size = actions.shape[0]
        actions_aug = torch.empty(
            (batch_size * 2, actions.shape[1]),
            dtype=actions.dtype,
            device=actions.device,
        )
        actions_aug[:batch_size] = actions
        actions_aug[batch_size:] = _mirror_joint_data(actions, joint_perm, joint_sign)
    else:
        actions_aug = None

    return obs_aug, actions_aug


def _mirror_observation_group(
    env: ManagerBasedRLEnv,
    group_name: str,
    obs: torch.Tensor,
    joint_perm: list[int],
    joint_sign: list[float],
) -> torch.Tensor:
    """Mirror one concatenated observation group using its configured terms."""
    mirrored = obs.clone()
    term_names = env.observation_manager.active_terms[group_name]
    term_dims = env.observation_manager.group_obs_term_dim[group_name]
    cursor = 0

    for term_name, term_shape in zip(term_names, term_dims):
        term_width = math.prod(term_shape)
        term_slice = slice(cursor, cursor + term_width)
        term = obs[..., term_slice]

        if term_name in _VECTOR_MIRROR_SIGNS:
            if term_width != len(_VECTOR_MIRROR_SIGNS[term_name]):
                raise ValueError(
                    f"Observation term '{group_name}.{term_name}' has width {term_width}, "
                    f"expected {len(_VECTOR_MIRROR_SIGNS[term_name])}."
                )
            mirrored[..., term_slice] = term * term.new_tensor(_VECTOR_MIRROR_SIGNS[term_name])
        elif term_name in _JOINT_TERMS:
            mirrored[..., term_slice] = _mirror_joint_data(term, joint_perm, joint_sign)
        elif term_name in _HEIGHT_SCAN_TERMS:
            mirrored[..., term_slice] = _mirror_height_scan(term)
        else:
            raise ValueError(
                f"No left-right symmetry rule is defined for observation term "
                f"'{group_name}.{term_name}'."
            )

        cursor += term_width

    if cursor != obs.shape[-1]:
        raise ValueError(
            f"Observation width mismatch for group '{group_name}': "
            f"transformed {cursor}, received {obs.shape[-1]}."
        )

    return mirrored


def _mirror_joint_data(
    joint_data: torch.Tensor,
    joint_perm: list[int],
    joint_sign: list[float],
) -> torch.Tensor:
    """Swap left/right legs and reverse hip-abduction signs."""
    if joint_data.shape[-1] != len(joint_perm):
        raise ValueError(f"Expected {len(joint_perm)} Go2 joint values, received {joint_data.shape[-1]}.")

    permutation = torch.tensor(joint_perm, dtype=torch.long, device=joint_data.device)
    sign = torch.tensor(joint_sign, dtype=joint_data.dtype, device=joint_data.device)
    return joint_data.index_select(-1, permutation) * sign


def _mirror_height_scan(height_scan: torch.Tensor) -> torch.Tensor:
    """Flip the 11-by-17 base height grid across the robot's left-right axis."""
    if height_scan.shape[-1] != 187:
        raise ValueError(f"Expected a 187-value height scan, received {height_scan.shape[-1]}.")

    # GridPatternCfg 默认 ordering="xy"，size=(1.6, 1.0) 对应 (y=11, x=17) 的网格。
    grid = height_scan.reshape(*height_scan.shape[:-1], 11, 17)
    return grid.flip(dims=[-2]).reshape_as(height_scan)