# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Base configuration for the velocity-tracking locomotion environments on rough terrain."""

import math
from dataclasses import MISSING

from isaaclab_neural.physics import NeRDSolverCfg
from isaaclab_newton.physics import (
    KaminoSCCCfg,
    KaminoSCCSolverCfg,
    MJWarpSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
    NewtonShapeCfg,
    SteelSolverCfg,
)
from isaaclab_ov.physics import OvPhysxCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg, RayCasterCfg, patterns
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.terrains.config.rough import ROUGH_TERRAINS_CFG
from isaaclab.utils import configclass, replace
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, ISAACLAB_NUCLEUS_DIR
from isaaclab.utils.noise import UniformNoiseCfg as Unoise
from isaaclab.visualizers import TrackingCameraCfg, VisualizerCfg

# IsaacRtxRendererCfg 在当前 Isaac Lab main 分支已被移除（Kit RTX renderer removed）
# from isaaclab_physx.renderers import IsaacRtxRendererCfg
from isaaclab_newton.renderers import NewtonWarpRendererCfg

from isaaclab_tasks.utils import PresetCfg

from . import mdp

##
# Physics backend presets
##


"""
PresetCfg 让命令行切换可行
框架会解析这个参数，去 PresetCfg 里找对应的候选（newton_mjwarp、newton_steel 等），用它覆盖 default，初始化对应的物理引擎。
Isaac Lab 的 CLI 支持通过 --physics 参数指定用哪个后端。当你把 RoughPhysicsCfg 赋给 SimulationCfg.physics 后，运行时可以用类似这样的命令切换：
"""
@configclass  # 配置类的装饰器（常见于 Isaac Lab / Hydra 风格的配置系统），让这个类可以像数据类一样被实例化、嵌套、覆盖。
class RoughPhysicsCfg(PresetCfg):
    """
    Shared backend presets for locomotion velocity environments.

    OvPhysxCfg(
    gpu_found_lost_pairs_capacity=2**​22,   # 调大碰撞缓冲
    solve_articulation_contact_last=True   # 改善关节接触求解
    )
    """

    """
    现在内存里躺着两份配置对象，一份 PhysX、一份 Newton。它们只是"备选项"，谁都没真正跑起来。
    
    真正决定用哪个引擎的，是后面把哪个配置塞进 SimulationCfg.physics 字段——这个字段默认是 None（即 PhysX），你把它覆盖成 NewtonCfg 才会切到 Newton 后端。
    
    而且 Isaac Lab 3.0 本身支持多物理后端并存，PhysX 和 Newton 可以同时存在，通过配置或命令行选择。
    """
    # patch 按"连续接触区域"算，不是按"刚体对"算。两个刚体之间如果只有一块连续的接触区域，那确实算 1 个 patch。但如果两个刚体之间有多块​​互不相连​​的接触区域，就会算成多个 patch
    ovphysx = OvPhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)  # OvPhysxCfg
    physx = ovphysx  

    # Newton 的默认主推求解器，兼顾精度与兼容性，是大多数任务的基准选择。NewtonCfg = 配置"用 Newton 引擎"。,里面的 solver_cfg=...SolverCfg = 配置"这个引擎用哪个求解器"。
    newton_mjwarp = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(
            njmax=1000,
            nconmax=300,
            cone="pyramidal",
            impratio=1.0,
            integrator="implicitfast",
            use_mujoco_contacts=False,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=2_500_000),
        num_substeps=2,
        debug_mode=False,
        default_shape_cfg=NewtonShapeCfg(margin=0.0, ke=160000.0, kd=1100.0),
    )

    # 从 mjwarp 用 replace 复制出来改的（只换了 solver_cfg，并指定了 Robot 这个 articulation），说明它是在 MJWarp 基础上针对特定机器人/任务微调的一套。
    newton_nerd = replace(newton_mjwarp, solver_cfg=NeRDSolverCfg(articulation="{ENV_REGEX_NS}/Robot"), num_substeps=1)

    # 这是 Skild AI 发布的刚体物理求解器，基于 Newton 构建，专门为加速具身学习训练设计，适合大规模机器人训练。
    newton_steel = NewtonCfg(
        solver_cfg=SteelSolverCfg(
            update_mass_matrix_interval=2,
            enable_joint_limits=True,
            contact_friction_gap_max=0.02,
            articulation_constraint_max=192,
            free_body_constraint_max=32,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=12_000_000),
        num_substeps=2,
        default_shape_cfg=NewtonShapeCfg(margin=0.01, ke=160000.0, kd=1100.0),
    )

    # Kamino 是极大坐标（maximal coordinate）求解器，擅长处理复杂关节系统、机械连杆这类耦合关节动力学。
    newton_kamino = NewtonCfg(
        solver_cfg=KaminoSCCSolverCfg(
            max_contacts_per_world=64,
            sparse_jacobian=True,
            sparse_dynamics=True,
            dynamics_solver_cfg=KaminoSCCCfg(bilateral_solver_type="LLTBRCM"),
        )
    )
    default = newton_mjwarp

# """
# 框架会​​根据你选的物理后端自动匹配对应的渲染器​​。
# 这正是这套设计的关键——渲染器不用你手动配，它跟着物理后端走。
# """
# @configclass
# class RendererPresetCfg(PresetCfg):
#     fast = NewtonWarpRendererCfg()
#     rtx = IsaacRtxRendererCfg()
#     default = fast


##
# Scene definition
##


@configclass
class MySceneCfg(InteractiveSceneCfg):
    """Configuration for the terrain scene with a legged robot."""

    # ground terrain,这部分负责生成地面
    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="generator",               # 用程序化生成地形，而不是加载现成模型。
        terrain_generator=ROUGH_TERRAINS_CFG,   # 引用一套"粗糙地形"的生成配置（粗糙地形常用于足式机器人训练，用来测行走稳定性）。
        max_init_terrain_level=5,               # 允许初始地形层级，控制机器人出生在哪种难度地形上。
        physics_material=sim_utils.PhysxRigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),                                      # 地面的物理材质，这里用 PhysxRigidBodyMaterialCfg，设置了摩擦系数（static/dynamic 都=1.0）和摩擦/恢复的 combine_mode="multiply"（多个材质接触时用相乘方式合并）。
        visual_material=sim_utils.MdlFileCfg(
            mdl_path=f"{ISAACLAB_NUCLEUS_DIR}/Materials/TilesMarbleSpiderWhiteBrickBondHoned/TilesMarbleSpiderWhiteBrickBondHoned.mdl",
            project_uvw=True,
            texture_scale=(0.25, 0.25),
        ),                                       # 视觉材质，用 MdlFileCfg 指定一个大理石纹理的 mdl 文件，texture_scale 控制纹理缩放。这印证了前面说的"物理材质"和"视觉材质"是分开的——物理管摩擦，视觉管长相。
        debug_vis=False,                         # 关闭调试可视化。
    )
    # robots
    robot: ArticulationCfg = MISSING             # 它表示"这个场景需要一个机器人"
    # sensors: the concrete implementation is selected automatically from the active physics backend;
    # backend-specific fields such as ``global_world_only`` are ignored by the backends that do not use them
    
    height_scanner = RayCasterCfg(               # 射线高度扫描仪，用来感知地形高度。它从机器人 base 出发，按 yaw 方向对齐，用 GridPatternCfg 打出一个 1.6×1.0 米、分辨率 0.1 米的网格射线，每 0.02 秒更新一次，检测射线打到地面（mesh_prim_paths=["/World/ground"]）的距离。这是足式机器人常用的"测地形"方式。
        prim_path="{ENV_REGEX_NS}/Robot/base",
        update_period=0.02,
        offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 20.0)),
        ray_alignment="yaw",
        pattern_cfg=patterns.GridPatternCfg(resolution=0.1, size=[1.6, 1.0]),
        debug_vis=False,
        mesh_prim_paths=["/World/ground"],
        global_world_only=True,
    )
    contact_forces = ContactSensorCfg(           # 接触力传感器，监听机器人各部位（[^/]* 匹配 base 下所有子部件）与地面的接触，记录 history_length=3 步的历史，track_air_time=True 表示记录"腾空时间"（脚离地多久），用于判断步态。update_period=0.005 是 5ms 更新一次。
        prim_path="{ENV_REGEX_NS}/Robot/[^/]*", history_length=3, track_air_time=True, update_period=0.005
    )
    # lights
    sky_light = AssetBaseCfg(                     # sky_light 配置一个天空穹顶光（DomeLightCfg），intensity=750 控制亮度，texture_file 指定一个天空 HDR 贴图（kloofendal 晴天天空）。它影响渲染的观感，也影响相机/视觉传感器的成像效果——这又接回前面聊的 renderer：灯光是渲染的一部分。
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


##
# MDP settings
##


@configclass
class CommandsCfg:
    """Command specifications for the MDP."""

    base_velocity = mdp.UniformVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        rel_standing_envs=0.02,
        rel_heading_envs=1.0,
        heading_command=True,
        heading_control_stiffness=0.5,
        debug_vis=True,
        ranges=mdp.UniformVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.0, 1.0), lin_vel_y=(-1.0, 1.0), ang_vel_z=(-1.0, 1.0), heading=(-math.pi, math.pi)  # heading：机器人在世界平面上，希望面朝的方向（绕世界 Z 的角度，也就是 yaw）
        ),
    )


@configclass
class ActionsCfg:
    """Action specifications for the MDP."""

    joint_pos = mdp.JointPositionActionCfg(asset_name="robot", joint_names=[".*"], scale=0.5, use_default_offset=True)


@configclass
class ObservationsCfg:
    """Observation specifications for the MDP."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group."""

        # observation terms (order preserved)
        base_lin_vel = ObsTerm(func=mdp.base_lin_vel, noise=Unoise(n_min=-0.1, n_max=0.1))
        base_ang_vel = ObsTerm(func=mdp.base_ang_vel, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(
            func=mdp.projected_gravity,
            noise=Unoise(n_min=-0.05, n_max=0.05),
        )  # 它能体现 roll、pitch，但看不出 yaw（水平转向）。
        velocity_commands = ObsTerm(func=mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos = ObsTerm(func=mdp.joint_pos_rel, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel = ObsTerm(func=mdp.joint_vel_rel, noise=Unoise(n_min=-1.5, n_max=1.5))    # joint_vel_rel：当前关节速度 − 默认初始关节速度,default_joint_vel 是资产初始化状态里设定的默认关节速度（很多机器人默认就是全 0）；
        actions = ObsTerm(func=mdp.last_action)
        """
        RayCasterSensor（射线投射传感器）的核心方法，它把"一束射线打到地面、量出距离"这件事，批量做成了一个高度图。原理可以拆成几步：

        本质：用射线测距得到高度
        它做的事情，概括成一句话就是：从传感器位置向下发射一束规则排列的射线，每根射线打到地面后返回一个距离，把这些距离整理成一张"高度图"。

        具体流程：

        ​​确定发射起点​​：以传感器所在位置（env 里 sensor 挂载的 prim，比如机器人 base）为基准，加上 offset 偏移（你配置里的 offset=RayCasterCfg.OffsetCfg(pos=(0,0,20))，就是先把起点抬高 20 米再往下射）。
        ​​按 pattern 排列射线​​：射线不是乱发的，而是按你配置的 pattern_cfg 排布。你用的是 GridPatternCfg(resolution=0.1, size=[1.6, 1.0])，意思是打出一个 1.6×1.0 米、格点间距 0.1 米的网格，每个格点发一根射线。
        ​​射线检测交点​​：每根射线沿指定方向（这里 ray_alignment="yaw"，即朝下）发射，检测它和 mesh_prim_paths=["/World/ground"]（地面）的碰撞交点。
        ​​算距离​​：记录每根射线从起点到交点的距离。这个距离就反映了"传感器到地面"的高度。
        ​​组装成高度图​​：把所有格点的距离按网格位置拼起来，就得到一张二维高度图（height map），形状就是网格的分辨率（比如 16×10）。
        """
        height_scan = ObsTerm(
            func=mdp.height_scan,
            params={"sensor_cfg": SceneEntityCfg("height_scanner")},
            noise=Unoise(n_min=-0.1, n_max=0.1),
            clip=(-1.0, 1.0),
        )   # height_scan 算出高度图 → 加噪声 → 裁剪到 [-1, 1]​​
 
        def __post_init__(self):
            self.enable_corruption = True  # 开启观测扰动（corruption）：一般是指观测管理器允许加噪声、延迟这类观测破坏；如果关掉，就算你在 ObsTerm 写了噪声配置也可能不生效（看版本实现）
            self.concatenate_terms = True  # 把所有观测项按顺序拼接成一个一维大向量喂给策略；如果设为 False，观测管理器会返回字典 {obs_name: tensor} 形式，而不是合并成单一张量

    # observation groups
    policy: PolicyCfg = PolicyCfg()


@configclass
class EventsCfg:
    """Configuration for events."""

    # startup
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,    # 用来在仿真里随机改物体碰撞材质属性
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),  # static_friction_range: (0.8, 0.8)：静摩擦固定为 0.8，不随机
            "static_friction_range": (0.8, 0.8),                    
            "dynamic_friction_range": (0.6, 0.6),                   # dynamic_friction_range: (0.6, 0.6)：动摩擦固定为 0.6，不随机
            "restitution_range": (0.0, 0.0),                        # restitution_range: (0.0, 0.0)：恢复系数固定 0，碰撞不回弹
            "num_buckets": 64,                                      # num_buckets：PhysX 下预创建 64 个材质桶。就算这里值固定，框架依然走这套材质分配流程；Newton 一般会忽略这个参数
        },
    )

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,                             # 调用刚体质量随机化工具
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),    # 选中机器人的 base 基座连杆
            # multiplicative +-25% log-uniform: scale-invariant across robot sizes with geometric mean 1.0
            "mass_distribution_params": (1 / 1.25, 1.25),               # 采样区间 [0.8, 1.25]，代表质量缩放倍数
            "operation": "scale",                                       # 乘性缩放，在原始质量上乘一个采样系数，不是直接赋值固定质量
            "distribution": "log_uniform",                              # 对数均匀分布。几何均值为 1，保证增减相对比例对称，适合域随机
        },
    )

    """
        asset_cfg：指定要操作的对象 —— 机器人，选中 base 这个连杆（机身基座）。
        com_range：质心偏移量的采样范围（单位 m）：
        x：在 -0.05 ~ +0.05 m 之间均匀随机偏移
        y：在 -0.05 ~ +0.05 m 之间均匀随机偏移
        z：在 -0.01 ~ +0.01 m 之间均匀随机偏移
    """
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,    # 基座质心随机化
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "com_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05), "z": (-0.01, 0.01)},
        },  
    )

    # reset
    """
    episode 结束 → reset 流程启动
    → 恢复机器人状态（位姿、关节、速度等）
    → 执行所有 mode="reset" 的 EventTerm（你的外力、质心随机这些）
    → 观测收集（obs）
    → 输出第一个 action，开始交互

    reset 时执行一次，是把"施加这个外力/力矩"这个动作做一次。一旦施加到刚体上，
    这个力/力矩会持续作用在 base 上，直到被清除、被覆盖，或者下一次 reset 重新设置
    """
    base_external_force_torque = EventTerm(
        func=mdp.apply_external_force_torque,   # 给刚体施加外部力 / 力矩
        mode="reset",                           # 每回合重置的时候执行一次
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "force_range": (0.0, 0.0),      # 施加的外力固定为 0，不施加外力
            "torque_range": (-0.0, 0.0),    # 施加的力矩固定为 0，不施加力矩
        },
    )

    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,    # 对机器人根刚体（base）的位姿、速度做均匀随机重置,属于初始状态随机化，用来避免策略只学会从固定起点出发，提升策略泛化能力
        mode="reset",
        params={
            # pose_range：位置、偏航角采样范围
            # x：-0.5～0.5 m；y：-0.5～0.5 m；yaw：-π～π，朝向可以是任意角度
            # 这里没有写 roll、pitch，一般默认保持水平
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {  # 根的六维速度（线速度 x/y/z + 角速度 roll/pitch/yaw），每个分量在区间内随机
                "x": (-0.5, 0.5),
                "y": (-0.5, 0.5),
                "z": (-0.5, 0.5),
                "roll": (-0.5, 0.5),
                "pitch": (-0.5, 0.5),
                "yaw": (-0.5, 0.5),
            },
        },
    )
    # 每一轮 reset，把机器人关节放到默认位置的 0.5～1.5 倍之间的随机位置，关节速度清零,  初始关节状态随机化，不让策略只会从固定初始关节构型起步，提升运控策略泛化。
    reset_robot_joints = EventTerm(
        func=mdp.reset_joints_by_scale,  # 按比例缩放关节默认位置，重置关节状态
        mode="reset",
        params={
            "position_range": (0.5, 1.5),   # 以关节的默认参考位置为中心，乘以 0.5～1.5 的系数，采样新的关节位置；是相对缩放，不是绝对角度
            "velocity_range": (0.0, 0.0),   # 关节初始速度固定为 0，不随机给初始速度
        },
    )

    # interval
    """
    拿到基座（root）当前的六维速度；
    按函数逻辑，替换 / 叠加一个采样出来的速度；
    效果表现：机器人的根速度瞬间变了，相当于猛地被推了一把
    """
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,   # 通过给根刚体设置一个瞬时速度实现 “推一下机器人,  训练策略在运动途中被干扰时，依然能稳定跟踪、不摔倒。
        mode="interval",                     # 不是 reset，也不是每一步都跑；是在 rollout 运行过程中，定时触发
        interval_range_s=(10.0, 15.0),       # 两次推送之间的间隔，随机在 10～15 秒
        params={"velocity_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5)}},  # 推送给基座的 x、y 方向速度扰动，范围 -0.5 ~ 0.5 m/s
    )


@configclass
class RewardsCfg:
    """Reward terms for the MDP."""

    # -- task
    track_lin_vel_xy_exp = RewTerm(
        func=mdp.track_lin_vel_xy_exp,   # xy 平面线速度指数跟踪奖励，用来让机器人基座线速度尽量贴近指令速度
        weight=1.0,                      # 这个奖励项权重是 1.0
        params={"command_name": "base_velocity", "std": math.sqrt(0.25)} # reward = torch.exp(- (ex**2 + ey**2) / (2 * std**2))  这个 e是指真实和指令之间的差距，  \(\sigma\) 控制 “奖励往下掉得多快，\(\sigma\) 越大：同样误差下，奖励更高，对误差更宽松； \(\sigma\) 越小：稍微有一点误差，奖励就掉得很快，要求更严格。
    )
    track_ang_vel_z_exp = RewTerm(  # 偏航角速度（z 方向角速度）指数跟踪奖励
        func=mdp.track_ang_vel_z_exp, weight=0.5, params={"command_name": "base_velocity", "std": math.sqrt(0.25)}
    )
    # -- penalties
    lin_vel_z_l2 = RewTerm(func=mdp.lin_vel_z_l2, weight=-2.0)  # 基座 z 方向线速度的 L2 惩罚项， v_z ** 2， 抑制机器人上下方向的竖直运动，不让它乱蹦、高度剧烈起伏，希望它尽量保持平稳、z 方向速度接近 0。
    ang_vel_xy_l2 = RewTerm(func=mdp.ang_vel_xy_l2, weight=-0.05) # 基座 roll、pitch 角速度（x、y 方向角速度）L2 惩罚，作用：抑制机身翻滚、俯仰转动，希望身体保持平稳，不要晃来晃去, 但机身一直静态斜着、稳稳歪着，它不怎么罚。
    dof_torques_l2 = RewTerm(func=mdp.joint_torques_l2, weight=-1.0e-5)  # 关节扭矩 L2 惩罚， 作用：惩罚扭矩过大，鼓励节能、平滑运动，避免输出很大力矩。
    dof_acc_l2 = RewTerm(func=mdp.joint_acc_l2, weight=-2.5e-7)          # 关节加速度 L2 惩罚， 抑制关节剧烈加速抖动，让运动更顺滑。
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)      # 动作变化率 L2 惩罚（上一步 action 和当前 action 的差），惩罚动作跳变，不让策略输出忽大忽小的抖动作，控制器更稳定。
    """
    def contact_force(env, sensor_cfg, threshold):
        # 1. 从场景里拿到传感器
        sensor = env.scene.sensors[sensor_cfg.name]   # 即 contact_forces

        # 2. 用正则过滤出目标 body 的索引
        #    body_names=".*THIGH" 匹配所有带 THIGH 的 body
        body_ids = sensor_cfg.body_ids  # 由 SceneEntityCfg 根据正则解析出匹配的 body 索引

        # 3. 读取这些 body 的接触力（形状 [num_envs, num_bodies, 3]）
        net_contact_forces = sensor.data.net_forces_w[:, body_ids]

        # 4. 计算力的大小（范数），判断是否超过阈值
        contact_forces = torch.norm(net_contact_forces, dim=-1)
        has_contact = contact_forces > threshold   # 超过 1.0 视为发生接触

        return has_contact  # 布尔值，[num_envs, num_bodies]
    """
    
    feet_air_time = RewTerm(
        func=mdp.feet_air_time,     # 步态塑形奖励（gait shaping term），核心目的是：逼机器人“抬脚迈步”，而不是“拖地滑行”
        weight=0.125,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*FOOT"),
            "command_name": "base_velocity",
            "threshold": 0.5,
        },
        
    )

    """
    "contact_forces"：是场景里这个接触传感器的名字；
    body_names=".*FOOT"：正则匹配，所有名字以 FOOT 结尾（或者包含 FOOT，看你命名）的刚体；
    Isaac Lab 内部会自动去这个传感器里查找，把匹配成功的刚体，收集它们在传感器里的编号，存进 sensor_cfg.body_ids。
    """

    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,        # 返回发生违规接触的 body 计数；
        weight=-1.0,
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=".*THIGH"), "threshold": 1.0}, # 筛选所有名字匹配 *THIGH（大腿）的刚体，用接触传感器看它们有没有接触,threshold=1.0：接触力超过这个阈值，就判定为发
    )
    # -- optional penalties
    flat_orientation_l2 = RewTerm(func=mdp.flat_orientation_l2, weight=0.0)  # 惩罚基座倾斜，让机器人尽量保持 “水平 / 竖直”；实现方式是对重力投影向量的 xy 分量做 L2 平方惩罚。
    dof_pos_limits = RewTerm(func=mdp.joint_pos_limits, weight=0.0)          # 当关节位置越过 soft limits（软限位）时施加惩罚；计算是每个越界关节偏离软限位的绝对值之和。



@configclass
class TerminationsCfg:
    """Termination terms for the MDP."""
    """
    time_out=True：这条结束标记为 truncation（截断）。状态本身不是吸收态，机器人还能继续走；计算 return / GAE 时，会 bootstrap（加上 γ V (s_next)）。
    
    time_out=False：这条结束标记为 terminated（真正终止）。算法默认认为后面没有未来奖励；等价于后续价值 = 0，不 bootstrap。
    """
    
    time_out = DoneTerm(func=mdp.time_out, time_out=True)  # 框架自带函数，判断是否到达单 episode 最大步数
    base_contact = DoneTerm(
        func=mdp.illegal_contact,       # 只要有接触超标, 触发 done
        params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names="base"), "threshold": 1.0},
    )


@configclass
class CurriculumCfg:
    """Curriculum terms for the MDP."""

    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)


##
# Environment configuration
##


VELOCITY_SIM_CFG = SimulationCfg(
    dt=0.005,                   
    render_interval=4,          # render_interval = 4：每跑 4 次物理步，才渲染一帧画面, 它控制的是 可视化 viewport（GUI 预览窗口）多久刷新一次，也就是你屏幕上看到的画面。它不直接等于相机传感器（策略输入）的渲染周期
    physics=RoughPhysicsCfg(),
    visualizer_cfgs=VisualizerCfg(      # 这是 Isaac Lab 里的可视化配置，用来在训练/推理时架设一台"追踪相机"拍摄画面，方便你观察机器人表现或录制视频
        cameras=[
            TrackingCameraCfg(
                eye=(1.8, -3.0, 1.1),
                lookat=(0.15, 0.0, 0.0),
                focal_length=26.0,
                track_path="robot",
                follow_heading=True,
                heading_smoothing_time_constant=0.2,
            )
        ]
    ),
)
"""Shared simulation defaults for locomotion velocity tasks."""

"""
ManagerBasedRLEnvCfg          ← 真正的基类（所有 RL 环境配置的根）
"""
@configclass
class LocomotionVelocityRoughEnvCfg(ManagerBasedRLEnvCfg):
    """Configuration for the locomotion velocity-tracking environment."""

    # Simulation settings
    sim: SimulationCfg = VELOCITY_SIM_CFG
    decimation: int = 4
    episode_length_s: float = 20.0
    # Scene settings
    scene: MySceneCfg = MySceneCfg(num_envs=4096, env_spacing=2.5)
    # Basic settings
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    # MDP settings
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    def __post_init__(self):
        """Post initialization."""
        self.sim.physics_material = self.scene.terrain.physics_material     # # 把地形的地面材质同步给物理仿真,这样计算才更真实

        # check if terrain levels curriculum is enabled - if so, enable curriculum for terrain generator
        # this generates terrains with increasing difficulty and is useful for training
        if getattr(self.curriculum, "terrain_levels", None) is not None:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = True      # 默认不开启课程
        else:
            if self.scene.terrain.terrain_generator is not None:
                self.scene.terrain.terrain_generator.curriculum = False

    """
    当从训练模式切到"测试/部署模式"（play mode）时，对配置做一系列调整，让测试环境更接近真实部署场景。
    """
    def play_mode(self):
        """Play-mode overrides shared by the velocity-tracking environments."""
        super().play_mode()
        # spawn the robot randomly in the grid (instead of their terrain levels)
        self.scene.terrain.max_init_terrain_level = None        # 取消初始地形等级限制，随机出生
        # reduce the number of terrains to save memory
        if self.scene.terrain.terrain_generator is not None:
            self.scene.terrain.terrain_generator.num_rows = 5   #  → 5 × 5 = 25 个地形块，SubTerrainBaseCfg 的默认尺寸是 (10.0, 10.0)，(10.0, 10.0)	5 × 5	50m × 50m
            self.scene.terrain.terrain_generator.num_cols = 5
            self.scene.terrain.terrain_generator.curriculum = False # 默认不开启课程
        # remove random pushing events
        self.events.base_external_force_torque = None       # 作用是把 events 配置中的两个事件项置空
        self.events.push_robot = None
