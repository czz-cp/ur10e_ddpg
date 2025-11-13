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
import time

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

def init_controller(model, data):
    """初始化控制器"""
    # 直接设置初始关节位置，使用位置控制
    # 不使用MuJoCo的执行器，而是直接设置关节角度

def ddpg_controller(model, data):
    """基于DDPG的控制器"""
    global ddpg_agent, env_instance
    
    if ddpg_agent is None or env_instance is None:
        return
    
    try:
        # 获取当前关节状态
        current_qpos = data.qpos[:6].copy()
        current_qvel = data.qvel[:6].copy()
        
        # 获取末端执行器和目标位置
        end_point = data.site_xpos[0].copy()  # 末端执行器位置
        goal = data.site_xpos[1].copy()       # 目标位置
        
        # 计算位置误差
        dist = goal - end_point
        
        # 构建状态向量（与训练时格式一致）
        state_vector = np.concatenate([
            current_qpos,      # 6个关节位置
            goal,              # 3维目标位置 (x, y, z)
            dist,              # 3维位置误差 (x, y, z)
            [0.0]              # 是否触碰到目标的标志 (0=未触碰, 1=已触碰)
        ])
        
        # 使���DDPG选择动作（推理模式，不添加噪声）
        action = ddpg_agent.select_action(state_vector)

        # 直接更新关节角度（位置控制）
        for i in range(6):
            # 确保动作在合理范围内
            action[i] = np.clip(action[i],
                              env_instance.action_bound0[0],
                              env_instance.action_bound0[1])
            # 直接更新关节位置，而不是控制信号
            data.qpos[i] += action[i]
            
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
    
    def run_inference(self, num_episodes=5, max_steps=1000):
        """运行推理"""
        print(f"开始推理，共运行 {num_episodes} 个回合，每回合最多 {max_steps} 步")
        
        # 设置全局代理
        global ddpg_agent, env_instance
        ddpg_agent = self.agent
        env_instance = self.env
        
        for episode in range(num_episodes):
            print(f"\n=== 第 {episode + 1} 回合 ===")
            
            # 重置环境
            state = self.env.reset()
            for j in range(6):
                data.qpos[j] = state[j]
            
            mj.mj_forward(model, data)
            mj.mj_step(model, data)
            
            total_reward = 0
            step = 0
            done = False
            
            # 获取初始状态信息
            end_point = data.site_xpos[0].copy()
            goal = data.site_xpos[1].copy()
            
            print(f"初始末端位置: ({end_point[0]:.3f}, {end_point[1]:.3f}, {end_point[2]:.3f})")
            print(f"目标位置: ({goal[0]:.3f}, {goal[1]:.3f}, {goal[2]:.3f})")
            
            start_time = time.time()
            
            while not done and step < max_steps:
                # 执行一步仿真（控制器会自动被调用）
                mj.mj_step(model, data)
                
                # 获取当前状态用于奖励计算
                current_qpos = data.qpos[:6].copy()
                end_point = data.site_xpos[0].copy()
                goal = data.site_xpos[1].copy()
                
                # 计算奖励（根据你的环境定义）
                dist = np.linalg.norm(goal - end_point)
                reward = -dist  # 简单距离奖励
                
                total_reward += reward
                
                # 检查是否完成（根据你的环境条件）
                if dist < 0.05:  # 如果距离小于5cm则认为完成
                    done = True
                    print(f"到达目标！距离: {dist:.3f}")
                
                step += 1
                
                # 每100步打印进度
                if step % 100 == 0:
                    print(f"步骤 {step}, 当前距离: {dist:.3f}, 累计奖励: {total_reward:.2f}")
            
            episode_time = time.time() - start_time
            
            # 最终状态
            final_end_point = data.site_xpos[0].copy()
            final_goal = data.site_xpos[1].copy()
            final_dist = np.linalg.norm(final_goal - final_end_point)
            
            print(f"回合 {episode + 1} 完成:")
            print(f"  步数: {step}")
            print(f"  总奖励: {total_reward:.2f}")
            print(f"  最终距离: {final_dist:.3f}")
            print(f"  耗时: {episode_time:.2f} 秒")
            print(f"  末端最终位置: ({final_end_point[0]:.3f}, {final_end_point[1]:.3f}, {final_end_point[2]:.3f})")
            print(f"  目标位置: ({final_goal[0]:.3f}, {final_goal[1]:.3f}, {final_goal[2]:.3f})")
            
            # 重置仿真以准备下一回合
            if episode < num_episodes - 1:
                print("准备下一回合...")
                time.sleep(1)  # 短暂暂停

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
    model_path = '../expur10e.'  # 模型保存路径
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
        inference.run_inference(num_episodes=3, max_steps=1000)
        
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