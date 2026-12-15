import math

import torch

from ..base.legged_robot import LeggedRobot


class ELF3(LeggedRobot):
    """为 ELF3 平地站立任务判定失去平衡。"""

    def _init_buffers(self):
        super()._init_buffers()
        # 头部不参与当前走停控制，避免策略通过颈部动作造成头部乱晃。
        self.head_dof_indices = torch.tensor(
            [self.dof_names.index('head_y_joint'), self.dof_names.index('head_z_joint')],
            device=self.device,
            dtype=torch.long,
        )

    def _compute_torques(self, actions):
        # 只屏蔽头部动作，其他 29 个关节仍完全使用策略输出。
        actions = actions.clone()
        actions[:, self.head_dof_indices] = 0.0
        return super()._compute_torques(actions)

    def check_termination(self):
        """在机身过低或过度倾斜时结束回合。"""
        super().check_termination()
        min_upright_cos = math.cos(math.radians(self.cfg.env.max_base_tilt_deg))
        too_low = self.root_states[:, 2] < self.cfg.env.min_base_height
        too_tilted = -self.projected_gravity[:, 2] < min_upright_cos
        fallen = too_low | too_tilted
        # 即使同一步到达时限，失衡也应计入终止惩罚。
        self.time_out_buf &= ~fallen
        self.reset_buf |= fallen
