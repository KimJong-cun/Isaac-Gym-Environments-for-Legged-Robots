from ..a1.a1_config import A1RoughCfg, A1RoughCfgPPO


class Go1FlatCfg(A1RoughCfg):
    """Go1 平地环境；未覆盖的关节默认角、控制、指令和奖励沿用 A1。"""

    class env(A1RoughCfg.env):
        num_envs = 128
        # 机身线速度、角速度、重力投影和速度指令各 3 维；
        # 关节位置偏差、关节速度和最近一次动作各 12 维，共 48 维。
        num_observations = 48

    class terrain(A1RoughCfg.terrain):
        mesh_type = 'plane'
        # 平地没有按难度划分的地块，也无需把地形高度采样拼进观测。
        curriculum = False
        measure_heights = False

    class init_state(A1RoughCfg.init_state):
        # 机身初始位置 [x, y, z]，单位为米；这里不是站立高度目标。
        pos = [0.0, 0.0, 0.35]

    class asset(A1RoughCfg.asset):
        file = '{LEGGED_GYM_ROOT_DIR}/resources/robots/go1/urdf/go1.urdf'
        name = 'go1'


class Go1FlatCfgPPO(A1RoughCfgPPO):
    """沿用 A1 的训练设置，单独保存 Go1 的日志和模型。"""

    class runner(A1RoughCfgPPO.runner):
        # train.py 和 play.py 默认在 logs/flat_go1 下保存和查找模型。
        experiment_name = 'flat_go1'
