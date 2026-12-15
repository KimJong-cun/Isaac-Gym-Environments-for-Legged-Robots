import torch

from .elf3_config import ELF3StopGaitCfg
from .elf3_stop import ELF3Stop


# 与 ROS2 基础策略的 joint_names 元数据顺序一致，不依赖仿真 DOF 枚举顺序。
ROS_POLICY_JOINTS = tuple(f'{name}_joint' for name in (
    'waist_y', 'waist_x', 'waist_z',
    *(f'{side}_{name}' for side in ('l', 'r') for name in (
        'hip_y', 'hip_x', 'hip_z', 'knee_y', 'ankle_y', 'ankle_x',
    )),
    *(f'{side}_{name}' for side in ('l', 'r') for name in (
        'shoulder_y', 'shoulder_x', 'shoulder_z', 'elbow_y', 'wrist_x', 'wrist_y', 'wrist_z',
    )),
))


class ELF3StopROS96(ELF3Stop):
    """策略只控制 29 个身体关节，仿真仍以 PD 保持两个头部关节。"""

    def _init_buffers(self):
        if self.num_actions != len(ROS_POLICY_JOINTS) or set(self.dof_names) != (
            set(ROS_POLICY_JOINTS) | {'head_y_joint', 'head_z_joint'}
        ):
            raise ValueError('ELF3 ROS96 requires 29 policy joints and two head DOFs')
        # 父类的 PD、力矩和动作历史缓冲按仿真 DOF 分配，而 PPO 对外只看 29 个动作。
        policy_actions = self.num_actions
        self.num_actions = self.num_dof
        try:
            super()._init_buffers()
        finally:
            self.num_actions = policy_actions
        self.policy_dof_ids = tuple(self.dof_names.index(name) for name in ROS_POLICY_JOINTS)
        self.policy_dof_indices = torch.tensor(self.policy_dof_ids, device=self.device)
        self.full_actions = torch.zeros_like(self.actions)

    def step(self, actions):
        self.full_actions[:, self.policy_dof_indices] = actions.to(self.device)
        return super().step(self.full_actions)

    def reset_idx(self, env_ids):
        super().reset_idx(env_ids)
        # 与 ROS2 策略的 reset 一致：新回合不能观测到上个回合的动作。
        self.actions[env_ids] = 0.0

    def _get_noise_scale_vec(self, cfg):
        self.add_noise = cfg.noise.add_noise
        scales = cfg.noise.noise_scales
        count = len(ROS_POLICY_JOINTS)
        noise = torch.zeros_like(self.obs_buf[0])
        noise[:3] = scales.ang_vel
        noise[3:6] = scales.gravity
        noise[6:6 + count] = scales.dof_pos
        noise[6 + count:6 + 2 * count] = scales.dof_vel
        return noise * cfg.noise.noise_level

    def compute_observations(self):
        idx = self.policy_dof_indices
        self.obs_buf = torch.cat((
            self.base_ang_vel,
            self.projected_gravity,
            self.dof_pos[:, idx] - self.default_dof_pos[:, idx],
            self.dof_vel[:, idx],
            self.actions[:, idx],
            self.commands[:, :3],
        ), dim=1)
        if self.add_noise:
            self.obs_buf += (2 * torch.rand_like(self.obs_buf) - 1) * self.noise_scale_vec

    def remap_init_checkpoint_state(self, state):
        """从同一资产的 110→31 专家迁移保留的观测列和动作行。"""
        count = self.num_dof
        indices = self.policy_dof_ids
        source = ELF3StopGaitCfg.normalization.obs_scales
        columns = (
            (3, 4, 5, 6, 7, 8)
            + tuple(start + idx for start in (12, 12 + count, 12 + 2 * count) for idx in indices)
            + (9, 10, 11)
        )
        scales = (
            (source.ang_vel,) * 3 + (1.0,) * 3
            + (source.dof_pos,) * len(indices) + (source.dof_vel,) * len(indices)
            + (1.0,) * len(indices) + (source.lin_vel, source.lin_vel, source.ang_vel)
        )
        if (state['actor.0.weight'].shape[1] != ELF3StopGaitCfg.env.num_observations
                or state['critic.0.weight'].shape[1] != ELF3StopGaitCfg.env.num_observations
                or state['std'].shape != (count,)):
            raise ValueError('ROS96 initialization expects a 110→31 ELF3StopGait checkpoint')

        result = dict(state)
        # 新观测保留物理单位；把旧观测缩放吸收进权重，而不是改变 ROS2 输入。
        for key in ('actor.0.weight', 'critic.0.weight'):
            result[key] = state[key][:, list(columns)] * state[key].new_tensor(scales)
        output_layer = max(int(key.split('.')[1]) for key in state if key.startswith('actor.'))
        for key in (f'actor.{output_layer}.weight', f'actor.{output_layer}.bias', 'std'):
            result[key] = state[key][list(indices)]
        return result
