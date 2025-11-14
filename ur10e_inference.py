"""
使用训练好的DDPG模型进行推理的脚本 - 修复版
"""
import mujoco as mj
from mujoco.glfw import glfw
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from ur10e_env import envCube
import torch
from DDPG import DDPG
import os
import time as time_module

# 基本设置
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
plt.rcParams['axes.unicode_minus'] = False

# MuJoCo设置
xml_path = './universal_robots_ur10e/ur10e_mujoco/scene.xml'
dirname = os.path.dirname(__file__)
abspath = os.path.join(dirname + "/" + xml_path)
xml_path = abspath

# MuJoCo数据结构
model = mj.MjModel.from_xml_path(xml_path)
data = mj.MjData(model)
cam = mj.MjvCamera()
opt = mj.MjvOption()
scene = mj.MjvScene(model, maxgeom=10000)
context = None  # 将在GLFW窗口创建后初始化

# 可视化设置
opt.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT] = False
opt.flags[mj.mjtVisFlag.mjVIS_CONTACTFORCE] = False
opt.flags[mj.mjtVisFlag.mjVIS_TRANSPARENT] = False

# 全局变量
button_left = False
button_middle = False
button_right = False
lastx = 0
lasty = 0

# DDPG代理全局变量
ddpg_agent = None
env_instance = None
target_init_global = None  # 保存全局原始目标位置

def init_controller(model, data):
    """初始化控制器"""
    # 直接设置初始关节位置，使用位置控制
    # 不使用MuJoCo的执行器，而是直接设置关节角度

def ddpg_controller(model, data):
    """基于DDPG的控制器"""
    # 🔧 修复：现在状态向量在主循环中处理，这个控制器只需要执行PD控制
    # 动作已经在主循环中设置到关节位置，这里只需要保持PD控制

    try:
        # 获取当前关节状态
        current_qpos = data.qpos[:6].copy()
        current_qvel = data.qvel[:6].copy()

        # 🔧 调试：每100步打印一次
        step_count = getattr(ddpg_controller, 'step_count', 0)
        if step_count % 100 == 0:
            print(f"DDPG控制器运行中... 关节位置: [{current_qpos[0]:.3f}, {current_qpos[1]:.3f}, {current_qpos[2]:.3f}]")
        ddpg_controller.step_count = step_count + 1

        # 使用手动PD控制保持当前位置（与训练代码一致）
        for i in range(6):
            # 目标位置就是当前MuJoCo中的位置（已经在主循环中更新）
            target_qpos = current_qpos[i]

            # 手动PD控制器计算力矩（使用训练代码的参数）
            # P增益: 6500 (前3个关节) 或 5000 (后3个关节)
            # D增益: 200
            kp = 6500 if i < 3 else 5000
            kd = 200

            # PD公式: 力矩 = -Kp * (当前位置 - 目标位置) - Kd * (当前速度)
            data.ctrl[i] = -kp * (data.qpos[i] - target_qpos) - kd * (data.qvel[i] - 0)

    except Exception as e:
        print(f"控制器错误: {e}")
        # 出错时停止所有关节
        for i in range(6):
            data.ctrl[i] = 0.0

def keyboard(window, key, scancode, act, mods):
    """键盘回调函数"""
    if act == glfw.PRESS and key == glfw.KEY_BACKSPACE:
        mj.mj_resetData(model, data)
        mj.mj_forward(model, data)
        print("重置仿真")

def mouse_button(window, button, act, mods):
    """鼠标按钮回调函数"""
    global button_left, button_middle, button_right
    button_left = (glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS)
    button_middle = (glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_MIDDLE) == glfw.PRESS)
    button_right = (glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS)
    glfw.get_cursor_pos(window)

def mouse_move(window, xpos, ypos):
    """鼠标移动回调函数"""
    global lastx, lasty, button_left, button_middle, button_right
    dx = xpos - lastx
    dy = ypos - lasty
    lastx = xpos
    lasty = ypos

    if (not button_left) and (not button_middle) and (not button_right):
        return

    width, height = glfw.get_window_size(window)
    PRESS_LEFT_SHIFT = glfw.get_key(window, glfw.KEY_LEFT_SHIFT) == glfw.PRESS
    PRESS_RIGHT_SHIFT = glfw.get_key(window, glfw.KEY_RIGHT_SHIFT) == glfw.PRESS
    mod_shift = (PRESS_LEFT_SHIFT or PRESS_RIGHT_SHIFT)

    if button_right:
        if mod_shift:
            action = mj.mjtMouse.mjMOUSE_MOVE_H
        else:
            action = mj.mjtMouse.mjMOUSE_MOVE_V
    elif button_left:
        if mod_shift:
            action = mj.mjtMouse.mjMOUSE_ROTATE_H
        else:
            action = mj.mjtMouse.mjMOUSE_ROTATE_V
    else:
        action = mj.mjtMouse.mjMOUSE_ZOOM

    mj.mjv_moveCamera(model, action, dx/height, dy/height, scene, cam)

def scroll(window, xoffset, yoffset):
    """滚轮回调函数"""
    action = mj.mjtMouse.mjMOUSE_ZOOM
    mj.mjv_moveCamera(model, action, 0.0, -0.05 * yoffset, scene, cam)

class DDPGInference:
    """DDPG推理类"""
    
    def __init__(self, model_path=None):
        """初始化推理环境"""
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        print(f"使用设备: {self.device}")
        
        self.env = envCube()
        self.state_dim = self.env.state_dim
        self.action_dim = self.env.action_dim
        self.max_action = [float(self.env.action_bound0[1]), float(self.env.action_bound1[1]), 
                          float(self.env.action_bound2[1]), float(self.env.action_bound3[1]),
                          float(self.env.action_bound4[1]), float(self.env.action_bound5[1])]
        self.max_action = torch.FloatTensor(self.max_action).to(self.device)
        
        # 创建DDPG智能体
        self.agent = DDPG(self.state_dim, self.action_dim, self.max_action)
        
        # 设置代理为评估模式
        self.agent.actor.eval()
        self.agent.critic.eval()
        
        # 加载训练好的模型
        if model_path:
            self.load_model(model_path)
        else:
            print("警告：未指定模型路径，使用随机初始化的模型")
    
    def load_model(self, model_path):
        """加载训练好的模型"""
        try:
            # 查找最新的模型文件
            if os.path.isdir(model_path):
                actor_files = [f for f in os.listdir(model_path) if f.startswith('actor') and f.endswith('.pth')]
                if actor_files:
                    # 按奖励值排序，选择最好的模型
                    actor_files.sort(key=lambda x: float(x.split('_')[0][5:]), reverse=True)
                    best_actor = actor_files[0]
                    best_critic = best_actor.replace('actor', 'critic')
                    
                    actor_path = os.path.join(model_path, best_actor)
                    critic_path = os.path.join(model_path, best_critic)
                    
                    print(f"加载Actor模型: {best_actor}")
                    print(f"加载Critic模型: {best_critic}")
                    
                    # 加载模型权重
                    self.agent.actor.load_state_dict(torch.load(actor_path, map_location=self.device))
                    self.agent.critic.load_state_dict(torch.load(critic_path, map_location=self.device))
                    
                    print("模型加载成功！")
                    print(f"Actor网络参数数量: {sum(p.numel() for p in self.agent.actor.parameters())}")
                    print(f"Critic网络参数数量: {sum(p.numel() for p in self.agent.critic.parameters())}")
                else:
                    print("未找到模型文件")
            else:
                print(f"模型路径不存在: {model_path}")
        except Exception as e:
            print(f"模型加载失败: {e}")
    
    def run_inference(self, model_ref, data_ref, num_episodes=5, max_steps=1000):
        """运行推理"""
        print(f"开始推理，共运行 {num_episodes} 个回合，每回合最多 {max_steps} 步")

        # 设置全局代理和MuJoCo对象
        global ddpg_agent, env_instance, model, data
        ddpg_agent = self.agent
        env_instance = self.env
        model = model_ref
        data = data_ref

        # 🔧 初始化时间变量（与训练代码一致）
        dt = 0.001  # 仿真时间步长，与训练代码一致
        sim_time = 0.0  # 仿真时间，避免与time模块命名冲突

        for episode in range(num_episodes):
            print(f"\n=== 第 {episode + 1} 回合 ===")

            # 重置环境
            state = self.env.reset()

            # 🔧 调试：打印环境生成的目标位置
            print(f"环境生成的目标位置: ({state[6]:.3f}, {state[7]:.3f}, {state[8]:.3f})")

            for j in range(6):
                data.qpos[j] = state[j]

            # 🔧 同步更新MuJoCo中的目标位置
            target_pos = [state[6], state[7], state[8]]  # 获取随机生成的目标位置
            data.site_xpos[1] = target_pos  # 更新MuJoCo中第2个site（目标）的位置

            # 🔧 保存原始目标位置（与训练代码一致）
            target_init = target_pos.copy()

            # 🔧 设置全局目标位置供控制器使用
            global target_init_global
            target_init_global = target_init.copy()

            # 🔧 调试：打印设置后的MuJoCo目标位置
            print(f"设置到MuJoCo的目标位置: ({data.site_xpos[1][0]:.3f}, {data.site_xpos[1][1]:.3f}, {data.site_xpos[1][2]:.3f})")

            mj.mj_forward(model, data)
            mj.mj_step(model, data)

            # 🔧 每个episode重置时间
            sim_time = 0.0
            total_reward = 0
            step = 0
            done = False

            # 获取初始状态信息
            end_point = data.site_xpos[0].copy()
            goal = data.site_xpos[1].copy()

            print(f"随机目标位置: ({target_init[0]:.3f}, {target_init[1]:.3f}, {target_init[2]:.3f})")
            print(f"初始末端位置: ({end_point[0]:.3f}, {end_point[1]:.3f}, {end_point[2]:.3f})")
            
            start_time = time_module.time()
            
            # 🔧 关键修复：初始化状态向量（与训练代码一致）
            end_point_dict = {'x': end_point[0], 'y': end_point[1], 'z': end_point[2]}
            goal_dict = {'x': target_init[0], 'y': target_init[1], 'z': target_init[2]}
            dist4 = np.array([goal_dict['x'] - end_point_dict['x'], goal_dict['y'] - end_point_dict['y'], goal_dict['z'] - end_point_dict['z']])
            state_vector = np.concatenate((state[:6], target_init, dist4, [0.]))  # 13维状态向量

            while not done and step < max_steps:
                # 🔧 关键修复：使用与训练完全相同的流程
                # 1. 使用当前状态向量选择动作（与训练一致）
                action = ddpg_agent.select_action(state_vector)

                # 2. 🔧 关键：调用env.step()更新状态（与训练一致）
                # 从MuJoCo获取当前末端位置用于环境计算
                current_end_point = data.site_xpos[0].copy()
                current_goal_pos = target_init_global.copy()
                end_point_for_env = {'x': current_end_point[0], 'y': current_end_point[1], 'z': current_end_point[2]}
                goal_for_env = {'x': current_goal_pos[0], 'y': current_goal_pos[1], 'z': current_goal_pos[2]}

                next_state, reward, done = self.env.step(action, current_goal_pos, goal_for_env, end_point_for_env)

                # 3. 更新状态向量用于下一步
                state_vector = next_state

                # 4. 同步更新MuJoCo中的关节位置（使用环境更新后的关节角度）
                for j in range(6):
                    data.qpos[j] = self.env.arm_info['theta'][j]

                # 5. 🔧 关键修复：使用与训练相同的时间步长控制
                time_prev = sim_time
                while (sim_time - time_prev < 1.0 / 60.0):  # 16.67个仿真步
                    mj.mj_forward(model, data)
                    sim_time += dt
                    mj.mj_step(model, data)

                # 6. 计算奖励（使用训练时的奖励函数结果）
                total_reward += reward

                # 7. 获取当前状态用于进度监控
                end_point = data.site_xpos[0].copy()
                dist = np.linalg.norm(np.array(target_init) - end_point)

                # 检查是否完成（环境已经计算过了，这里同步检查）
                if done:
                    print(f"到达目标！距离: {dist:.3f}")

                step += 1

                # 每100步打印进度
                if step % 100 == 0:
                    print(f"步骤 {step}, 当前距离: {dist:.3f}, 累计奖励: {total_reward:.2f}")
            
            episode_time = time_module.time() - start_time
            
            # 最终状态
            final_end_point = data.site_xpos[0].copy()
            final_dist = np.linalg.norm(np.array(target_init) - final_end_point)

            print(f"回合 {episode + 1} 完成:")
            print(f"  步数: {step}")
            print(f"  总奖励: {total_reward:.2f}")
            print(f"  最终距离: {final_dist:.3f}")
            print(f"  耗时: {episode_time:.2f} 秒")
            print(f"  末端最终位置: ({final_end_point[0]:.3f}, {final_end_point[1]:.3f}, {final_end_point[2]:.3f})")
            print(f"  目标位置: ({target_init[0]:.3f}, {target_init[1]:.3f}, {target_init[2]:.3f})")
            
            # 重置仿真以准备下一回合
            if episode < num_episodes - 1:
                print("准备下一回合...")
                time_module.sleep(1)  # 短暂暂停

def main():
    """主函数"""
    # 初始化GLFW
    if not glfw.init():
        print("GLFW初始化失败")
        return
    
    window = glfw.create_window(1200, 900, "UR10e DDPG Inference", None, None)
    if not window:
        print("创建窗口失败")
        glfw.terminate()
        return
        
    glfw.make_context_current(window)
    glfw.swap_interval(1)

    # 在OpenGL上下文创建后初始化MjrContext
    global context
    context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150.value)
    print("渲染上下文创建成功")

    # 设置回调函数
    glfw.set_key_callback(window, keyboard)
    glfw.set_cursor_pos_callback(window, mouse_move)
    glfw.set_mouse_button_callback(window, mouse_button)
    glfw.set_scroll_callback(window, scroll)

    # 设置相机
    mj.mjv_defaultCamera(cam)
    mj.mjv_defaultOption(opt)
    cam.azimuth = 118.00000000000006
    cam.elevation = -52.800000000000004
    cam.distance = 2.840250715599666
    cam.lookat = np.array([-0.02409581650619193, 0.010921802046488856, 0.24125779903848252])

    # 创建推理对象（要先创建这个，因为控制器需要用到）
    model_path = './expur10e1/expur10e./'  # 模型保存路径
    inference = DDPGInference(model_path)

    # 设置全局变量（控制器需要用到）
    global ddpg_agent, env_instance
    ddpg_agent = inference.agent
    env_instance = inference.env

    # 初始化控制器
    init_controller(model, data)

    # 设置DDPG控制器
    mj.set_mjcb_control(ddpg_controller)
    print("DDPG控制器已设置")
    
    # 运行推理
    try:
        # 设置视口用于渲染
        viewport_width, viewport_height = glfw.get_framebuffer_size(window)
        viewport = mj.MjrRect(0, 0, viewport_width, viewport_height)
        
        print("\n开始推理演示...")
        print("按 Ctrl+C 中断推理")
        
        # 运行推理
        inference.run_inference(model, data, num_episodes=3, max_steps=1000)
        
    except KeyboardInterrupt:
        print("\n推理被用户中断")
    except Exception as e:
        print(f"推理过程中发生错误: {e}")
    finally:
        # 清理
        glfw.terminate()
        print("仿真结束")

if __name__ == "__main__":
    main()