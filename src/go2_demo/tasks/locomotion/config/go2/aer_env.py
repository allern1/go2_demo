from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv
from isaaclab.managers import CommandManager, CurriculumManager, RewardManager, TerminationManager


# 继承自 RewardManager，并重写了奖励组合方法 compute
class AERRewardManager(RewardManager):
    positive_terms = {
        "track_lin_vel_xy",
        "track_lin_vel_xy_exp",
        "track_ang_vel_z",
        "track_ang_vel_z_exp",
        "energy_new_actual",
    }
    sigma_aux = 0.2

    def compute(self, dt: float) -> torch.Tensor:
        self._reward_buf[:] = 0.0
        positive_reward = torch.zeros_like(self._reward_buf)
        negative_reward = torch.zeros_like(self._reward_buf)
        for term_idx, (name, term_cfg) in enumerate(zip(self._term_names, self._term_cfgs)):
            step_reward = self._step_reward[:, term_idx]
            if term_cfg.weight == 0.0:
                step_reward[:] = 0.0
                continue

            value = term_cfg.func(self._env, **term_cfg.params)
            if isinstance(value, torch.Tensor) and value.shape == step_reward.shape:
                torch.mul(value, term_cfg.weight, out=step_reward)
            else:
                step_reward[:] = value * term_cfg.weight

            if name in self.positive_terms:
                positive_reward += step_reward
            else:
                negative_reward += step_reward

        self._episode_sum_buf.add_(self._step_reward, alpha=dt)
        self._reward_buf[:] = positive_reward * torch.exp(negative_reward / self.sigma_aux) * dt
        return self._reward_buf


# 继承自 ManagerBasedRLEnv，相比官方示例替换了奖励管理类
class AERManagerBasedRLEnv(ManagerBasedRLEnv):
    def load_managers(self):
        # note: this order is important since observation manager needs to know the command and action managers
        # and the reward manager needs to know the termination manager
        # -- command manager
        self.command_manager: CommandManager = CommandManager(self.cfg.commands, self)
        print("[INFO] Command Manager: ", self.command_manager)

        # call the parent-of-parent loader (ManagerBasedEnv) for recorders, actions, observations and events.
        ManagerBasedEnv.load_managers(self)

        # prepare the managers
        # -- termination manager
        self.termination_manager = TerminationManager(self.cfg.terminations, self)
        print("[INFO] Termination Manager: ", self.termination_manager)
        # -- reward manager
        # 替换成我们自定义的奖励管理类
        self.reward_manager = AERRewardManager(self.cfg.rewards, self)
        print("[INFO] Reward Manager: ", self.reward_manager)
        # -- curriculum manager
        self.curriculum_manager = CurriculumManager(self.cfg.curriculum, self)
        print("[INFO] Curriculum Manager: ", self.curriculum_manager)

        # setup the action and observation spaces for Gym
        self._configure_gym_env_spaces()

        # perform events at the start of the simulation
        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")
