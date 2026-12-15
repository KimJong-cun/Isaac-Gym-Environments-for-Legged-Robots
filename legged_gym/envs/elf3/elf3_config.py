from ..base.legged_robot_config import LeggedRobotCfg, LeggedRobotCfgPPO


class ELF3FlatCfg(LeggedRobotCfg):
    """ELF3 31 自由度平地原地平衡任务。"""

    class env(LeggedRobotCfg.env):
        num_envs = 1024
        num_actions = 31
        # 机身状态和速度指令共 12 维，关节位置、速度、上一步动作各 31 维。
        num_observations = 12 + 3 * num_actions
        min_base_height = 0.75  # 平地上机身根节点的最低高度，单位 m。
        max_base_tilt_deg = 45.0

    class terrain(LeggedRobotCfg.terrain):
        mesh_type = 'plane'
        curriculum = False
        measure_heights = False

    class init_state(LeggedRobotCfg.init_state):
        pos = [0.0, 0.0, 1.04]
        # 髋、膝、踝俯仰之和为零，让微屈膝时的脚底仍与平地平行。
        default_joint_angles = {
            'waist_y_joint': 0.0,
            'waist_x_joint': 0.0,
            'waist_z_joint': 0.0,
            'l_hip_y_joint': -0.3,
            'l_hip_x_joint': 0.0,
            'l_hip_z_joint': 0.0,
            'l_knee_y_joint': 0.6,
            'l_ankle_y_joint': -0.3,
            'l_ankle_x_joint': 0.0,
            'r_hip_y_joint': -0.3,
            'r_hip_x_joint': 0.0,
            'r_hip_z_joint': 0.0,
            'r_knee_y_joint': 0.6,
            'r_ankle_y_joint': -0.3,
            'r_ankle_x_joint': 0.0,
            'l_shoulder_y_joint': 0.2,
            'l_shoulder_x_joint': 0.2,
            'l_shoulder_z_joint': 0.0,
            'l_elbow_y_joint': 0.6,
            'l_wrist_x_joint': 0.0,
            'l_wrist_y_joint': 0.0,
            'l_wrist_z_joint': 0.0,
            'r_shoulder_y_joint': 0.2,
            'r_shoulder_x_joint': -0.2,
            'r_shoulder_z_joint': 0.0,
            'r_elbow_y_joint': 0.6,
            'r_wrist_x_joint': 0.0,
            'r_wrist_y_joint': 0.0,
            'r_wrist_z_joint': 0.0,
            'head_z_joint': 0.0,
            'head_y_joint': 0.0,
        }

    class control(LeggedRobotCfg.control):
        # 身体关节增益参考随桌面项目提供的步行策略，头部参考同项目仿真配置。
        stiffness = {
            'waist_y': 108.448, 'waist_x': 162.672, 'waist_z': 176.421,
            'hip_y': 176.421, 'hip_x': 176.421, 'hip_z': 54.224,
            'knee_y': 176.421, 'ankle_y': 33.493, 'ankle_x': 10.0,
            'shoulder_y': 54.224, 'shoulder_x': 54.224, 'shoulder_z': 16.747,
            'elbow_y': 54.224, 'wrist': 16.747, 'head': 16.747,
        }
        damping = {
            'waist_y': 6.904, 'waist_x': 10.356, 'waist_z': 11.231,
            'hip_y': 11.231, 'hip_x': 11.231, 'hip_z': 3.452,
            'knee_y': 11.231, 'ankle_y': 2.132, 'ankle_x': 1.0,
            'shoulder_y': 3.452, 'shoulder_x': 3.452, 'shoulder_z': 1.066,
            'elbow_y': 3.452, 'wrist': 1.066, 'head': 1.066,
        }
        action_scale = 0.25

    class asset(LeggedRobotCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/elf3/elf3_dof31/urdf/elf3.urdf'
        name = 'elf3'
        # 取自原配 MuJoCo elf3.xml 的逐关节 armature，保留电机等效转动惯量。
        dof_armature = {
            'waist_y_joint': 0.0274702,
            'waist_x_joint': 0.0412054,
            'waist_z_joint': 0.044688,
            'l_hip_y_joint': 0.044688, 'r_hip_y_joint': 0.044688,
            'l_hip_x_joint': 0.044688, 'r_hip_x_joint': 0.044688,
            'l_hip_z_joint': 0.0137351, 'r_hip_z_joint': 0.0137351,
            'l_knee_y_joint': 0.044688, 'r_knee_y_joint': 0.044688,
            'l_ankle_y_joint': 0.00848397, 'r_ankle_y_joint': 0.00848397,
            'l_ankle_x_joint': 0.00551458, 'r_ankle_x_joint': 0.00551458,
            'l_shoulder_y_joint': 0.0137351, 'r_shoulder_y_joint': 0.0137351,
            'l_shoulder_x_joint': 0.0137351, 'r_shoulder_x_joint': 0.0137351,
            'l_shoulder_z_joint': 0.00424198, 'r_shoulder_z_joint': 0.00424198,
            'l_elbow_y_joint': 0.0137351, 'r_elbow_y_joint': 0.0137351,
            'l_wrist_x_joint': 0.00424198, 'r_wrist_x_joint': 0.00424198,
            'l_wrist_y_joint': 0.00424198, 'r_wrist_y_joint': 0.00424198,
            'l_wrist_z_joint': 0.00424198, 'r_wrist_z_joint': 0.00424198,
            'head_y_joint': 0.00424198, 'head_z_joint': 0.00424198,
        }
        foot_name = 'ankle_x_link'
        penalize_contacts_on = ['hip_y_link', 'knee_y_link', 'wrist', 'shoulder']
        terminate_after_contacts_on = ['torso_link', 'head']
        flip_visual_attachments = False
        # 首版关闭机器人内部自碰撞，保留脚底等部位与地面的接触。
        self_collisions = 1

    class commands(LeggedRobotCfg.commands):
        heading_command = False

        class ranges(LeggedRobotCfg.commands.ranges):
            lin_vel_x = [0.0, 0.0]
            lin_vel_y = [0.0, 0.0]
            ang_vel_yaw = [0.0, 0.0]

    class domain_rand(LeggedRobotCfg.domain_rand):
        push_robots = False
        randomize_pd_gains = False

    class rewards(LeggedRobotCfg.rewards):
        base_height_target = 1.03
        soft_dof_pos_limit = 0.9

        class scales(LeggedRobotCfg.rewards.scales):
            termination = -25.0
            orientation = -2.0
            base_height = -4.0
            dof_pos_limits = -1.0
            feet_air_time = 0.0

    class viewer(LeggedRobotCfg.viewer):
        pos = [2.7, 1.8, 1.55]
        lookat = [0.0, 0.0, 0.8]


class ELF3FlatCfgPPO(LeggedRobotCfgPPO):
    class policy(LeggedRobotCfgPPO.policy):
        init_noise_std = 0.5

    class runner(LeggedRobotCfgPPO.runner):
        experiment_name = 'flat_elf3'
        max_iterations = 600


class ELF3WalkCfg(ELF3FlatCfg):
    """ELF3 平地低速步行任务。"""

    class asset(ELF3FlatCfg.asset):
        # 直走环境放开前臂、手腕与腰身的接触，以及左右腿之间的接触。
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/elf3/elf3_dof31/urdf/elf3_walk_self_collision.urdf'
        self_collisions = 0

    class env(ELF3FlatCfg.env):
        num_observations = ELF3FlatCfg.env.num_observations + 2  # 步态相位的 sin/cos

    class domain_rand(ELF3FlatCfg.domain_rand):
        # 论文 III-G 节列出随机化项目。以下幅度为 ELF3 直走续训的初值。
        randomize_base_mass = True
        added_mass_range = [-0.5, 0.5]  # 机身基座的附加质量，单位 kg。
        randomize_pd_gains = True
        kp_scale_range = [0.95, 1.05]
        kd_scale_range = [0.95, 1.05]
        push_robots = True
        push_interval_s = 8.0
        max_push_vel_xy = 0.15  # 沿机身偏航侧向的速度增量上限，单位 m/s。

    class commands(ELF3FlatCfg.commands):
        hold_start_heading = True
        heading_hold_gain = 0.5  # 目标朝向误差到偏航角速度指令的比例增益，单位 1/s。
        heading_hold_max_yaw_rate = 0.25  # 回正指令的绝对值上限，单位 rad/s。

        class ranges(ELF3FlatCfg.commands.ranges):
            # 基类会将水平速度模长不超过 0.2 m/s 的指令清零。
            lin_vel_x = [0.25, 0.5]

    class gait:
        cycle_time = 1.0  # 一个完整左右步态周期，单位 s。
        stance_ratio = 0.6  # 每只脚的支撑比例，超过半周期以保留双脚支撑。
        contact_force_threshold = 5.0  # 判定触地的竖直力，单位 N。
        swing_clearance = 0.06  # 摆动中点的目标最小净空，单位 m。
        stance_knee_target = 0.2  # 支撑腿保留微屈，单位 rad。
        stance_knee_width = 0.25  # 伸膝奖励的误差尺度，单位 rad。
        waist_yaw_deadband_deg = 10.0  # 中立位两侧的免罚角度。
        hip_roll_deadband_deg = 5.0  # 保留小幅侧向平衡动作，抑制明显内扣和外展。
        shoulder_roll_deadband_deg = 5.0  # X 轴相对各侧默认外展角的单侧免罚角。
        shoulder_pitch_deadband_deg = 25.0  # Y 轴留出前后摆臂的空间。
        shoulder_yaw_deadband_deg = 20.0  # Z 轴相对默认角的单侧免罚角。
        elbow_deadband_deg = 15.0  # 相对默认屈肘角的单侧免罚角，保留摆臂空间。
        wrist_deadband_deg = 10.0  # 各腕轴相对默认角的单侧免罚角。

    class rewards(ELF3FlatCfg.rewards):
        arm_torso_clearance_m = 0.02  # 前臂和手腕近似表面与躯干之间预留 2 cm。
        arm_torso_deficit_scale_m = 0.04  # 每侧净空缺口为 4 cm 时，原始代价为 1。

        class scales(ELF3FlatCfg.rewards.scales):
            tracking_lin_vel = 1.5
            tracking_ang_vel = 1.0
            dof_acc = -3.75e-7
            # 步态奖励参考论文表 IV，权重按 ELF3 的步态表现调整。
            walk_contact = 1.0
            walk_swing_clearance = -25.0
            walk_straight_knee = 0.1
            walk_foot_drag = -0.8
            walk_waist_yaw = -2.0
            walk_hip_roll_limit = -3.0
            walk_shoulder_roll_limit = -3.0
            # 旧策略的 Y、Z 轴偏差较大，先用较轻的权重引导肩部回到免罚范围。
            walk_shoulder_pitch_limit = -0.25
            walk_shoulder_yaw_limit = -0.25
            walk_elbow_limit = -1.0
            walk_wrist_limit = -0.25  # 六个腕轴的超限量累加，单轴使用较轻权重。
            walk_arm_torso_clearance = -1.0


class ELF3WalkCfgPPO(ELF3FlatCfgPPO):
    class runner(ELF3FlatCfgPPO.runner):
        experiment_name = 'walk_elf3'


class ELF3StopCfg(ELF3WalkCfg):
    """从直走切换到静止站立的平地任务。"""

    # 沿用直走的碰撞资产与过滤：左右腿之间、腕部与腰身之间可接触。
    class domain_rand(ELF3FlatCfg.domain_rand):
        # 只新增轻量侧向推扰，不同时开启质量与 PD 增益随机化。
        push_robots = True
        push_interval_s = 8.0
        max_push_vel_xy = 0.15  # 侧向速度增量上限，单位 m/s。

    class stop:
        walk_time_range_s = [3.0, 7.0]
        walk_only_probability = 0.2  # 保留持续直走样本，维持专家已有的步态。
        slowdown_time_s = 0.6
        slowdown_sigma_m_s = 0.15
        stand_speed_limit_m_s = 0.1
        stand_hold_s = 1.5
        stand_base_spin_sigma_rad_s = 0.5
        stand_joint_speed_sigma_rad_s = 0.5

    class rewards(ELF3WalkCfg.rewards):
        class scales(ELF3WalkCfg.rewards.scales):
            walk_arm_torso_clearance = 0.0  # 走停任务继续使用原来的奖励配置。
            # W2S 权重取自论文表 IV，站立选用适合 ELF3 的一组奖励。
            stop_swing_clearance = -20.0
            stop_contact = 1.0
            stop_slowdown = 0.1
            stop_foot_drag = -0.1
            stop_stand_contact = 2.5
            stop_stand_base_motion = 2.5
            stop_stand_feet_flat = 2.5
            stop_stand_stillness = 2.0
            stop_stand_foot_drag = -0.2


class ELF3StopCfgPPO(ELF3WalkCfgPPO):
    class runner(ELF3WalkCfgPPO.runner):
        experiment_name = 'stop_elf3'
        init_checkpoint = '{LEGGED_GYM_ROOT_DIR}/experts/elf3_walk_v1/model_5000.pt'
        # 随机回合长度会跳过停步计划中的初始行走段。
        init_at_random_ep_len = False


class ELF3StopGaitCfg(ELF3StopCfg):
    """从已验收的 stop 策略续训，显式提供三阶段状态。"""

    class env(ELF3StopCfg.env):
        num_observations = ELF3StopCfg.env.num_observations + 3  # WALK/W2S/STAND one-hot


class ELF3StopGaitCfgPPO(ELF3StopCfgPPO):
    class runner(ELF3StopCfgPPO.runner):
        experiment_name = 'stop_elf3_gait'
        # checkpoint 从 8500 轮载入，再续训 600 轮。
        max_iterations = 600
        init_checkpoint = (
            '{LEGGED_GYM_ROOT_DIR}/logs/stop_elf3/'
            'Dec08_10-20-07_walk_to_stand_leg_collision_push_from7500/model_8500.pt'
        )
        allow_input_size_change = True


class ELF3StopROS96Cfg(ELF3StopCfg):
    """匹配 ROS2 基础步态策略的输入/输出接口，保留走停奖励。"""

    class env(ELF3StopCfg.env):
        num_actions = 29
        num_observations = 9 + 3 * num_actions


class ELF3StopROS96CfgPPO(ELF3StopCfgPPO):
    class runner(ELF3StopCfgPPO.runner):
        experiment_name = 'stop_elf3_ros96'
        run_name = 'from8800'
        max_iterations = 300
        init_checkpoint = (
            '{LEGGED_GYM_ROOT_DIR}/logs/stop_elf3_gait/'
            'Dec08_12-41-40_/model_8800.pt'
        )
        remap_init_checkpoint = True
