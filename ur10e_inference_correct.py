#!/usr/bin/env python3
"""
UR10e DDPG模型推理验证脚本 - 基于正确的ur5e版本重写
"""

import mujoco as mj
from mujoco.glfw import glfw
import numpy as np
import matplotlib.pyplot as plt
import torch
from ur10e_env import envCube
from DDPG import DDPG
import os
import argparse

# 基本设置
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"
plt.rcParams['axes.unicode_minus']=False

def keyboard(window, key, scancode, act, mods):
    if act == glfw.PRESS and key == glfw.KEY_BACKSPACE:
        mj.mj_resetData(model, data)
        mj.mj_forward(model, data)

def mouse_button(window, button, act, mods):
    global button_left, button_middle, button_right
    button_left = (glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_LEFT) == glfw.PRESS)
    button_middle = (glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_MIDDLE) == glfw.PRESS)
    button_right = (glfw.get_mouse_button(window, glfw.MOUSE_BUTTON_RIGHT) == glfw.PRESS)
    glfw.get_cursor_pos(window)

def mouse_move(window, xpos, ypos):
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
        action = mj.mjtMouse.mjMOUSE_MOVE_H if mod_shift else mj.mjtMouse.mjMOUSE_MOVE_V
    elif button_left:
        action = mj.mjtMouse.mjMOUSE_ROTATE_H if mod_shift else mj.mjtMouse.mjMOUSE_ROTATE_V
    else:
        action = mj.mjtMouse.mjMOUSE_ZOOM
    mj.mjv_moveCamera(model, action, dx/height, dy/height, scene, cam)

def scroll(window, xoffset, yoffset):
    action = mj.mjtMouse.mjMOUSE_ZOOM
    mj.mjv_moveCamera(model, action, 0.0, -0.05 * yoffset, scene, cam)

def init_controller(model, data):
    """初始化力矩伺服器"""
    for i in range(6):
        set_torque_servo(i, 1)

def set_torque_servo(actuator_no, flag):
    """设置力矩伺服器"""
    if flag == 0:
        model.actuator_gainprm[actuator_no, 0] = 0
    else:
        model.actuator_gainprm[actuator_no, 0] = 1

def controller(model, data):
    """PD控制器"""
    for i in range(6):
        data.ctrl[i] = -3500 * (data.qpos[i] - state[i]) - 100 * (data.qvel[i] - 0)

class DDPGInference:
    """DDPG推理类 - 基于正确的ur5e版本"""

    def __init__(self, model_path=None, device='cuda'):
        """初始化推理环境"""
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.env = envCube()
        self.state_dim = self.env.state_dim
        self.action_dim = self.env.action_dim
        self.max_action = [float(self.env.action_bound0[1]), float(self.env.action_bound1[1]),
                          float(self.env.action_bound2[1]), float(self.env.action_bound3[1]),
                          float(self.env.action_bound4[1]), float(self.env.action_bound5[1])]
        self.max_action = torch.FloatTensor(self.max_action).to(self.device)

        # 创建DDPG智能体
        self.agent = DDPG(self.state_dim, self.action_dim, self.max_action)

        # 设置为评估模式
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
            # 直接指定最佳模型文件
            best_actor = "actor939.7275043156923_1700.pth"
            best_critic = "critic939.7275043156923_1700.pth"

            actor_path = os.path.join(model_path, best_actor)
            critic_path = os.path.join(model_path, best_critic)

            if os.path.exists(actor_path) and os.path.exists(critic_path):
                print(f"📥 加载指定最佳模型: {best_actor}, {best_critic}")

                self.agent.actor.load_state_dict(torch.load(actor_path, map_location=self.device))
                self.agent.critic.load_state_dict(torch.load(critic_path, map_location=self.device))

                print(f"✅ 模型加载成功!")
                print(f"   奖励值: 939.73 (episode 1700)")
                print(f"   状态维度: {self.state_dim}")
                print(f"   动作维度: {self.action_dim}")
                return True
            else:
                print(f"❌ 模型文件不存在: {actor_path} 或 {critic_path}")
                return False

        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            return False

    def run_inference(self, num_episodes=5, visualize=True):
        """运行推理"""
        print(f"\n🚀 开始推理，共运行 {num_episodes} 个回合")

        results = []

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

            # 🔧 关键修复：按照ur5e的正确方式构建状态
            # 获取初始状态 - 使用MuJoCo的site位置
            end_point = {'x': data.site_xpos[0][0], 'y': data.site_xpos[0][1], 'z': data.site_xpos[0][2]}
            goal = {'x': data.site_xpos[1][0], 'y': data.site_xpos[1][1], 'z': data.site_xpos[1][2]}

            print(f"📍 位置验证:")
            print(f"   末端点: [{end_point['x']:.3f}, {end_point['y']:.3f}, {end_point['z']:.3f}]")
            print(f"   目标点(site): [{goal['x']:.3f}, {goal['y']:.3f}, {goal['z']:.3f}]")
            print(f"   目标点(env): [{state[6]:.3f}, {state[7]:.3f}, {state[8]:.3f}]")

            # 构建距离向量
            dist4 = np.array([goal['x'] - end_point['x'], goal['y'] - end_point['y'], goal['z'] - end_point['z']])
            state = np.concatenate((state, dist4, [0.]), axis=0)

            # 保存目标位置用于env.step()
            target_init = [state[6], state[7], state[8]]

            print(f"   初始距离: {np.linalg.norm(dist4):.4f}m")

            # 记录初始动作
            if step == 0:
                initial_action = self.agent.select_action(state)
                print(f"   初始动作: {initial_action}")

            while not done:
                # 获取当前状态 - 使用MuJoCo的site位置
                end_point = {'x': data.site_xpos[0][0], 'y': data.site_xpos[0][1], 'z': data.site_xpos[0][2]}
                goal = {'x': data.site_xpos[1][0], 'y': data.site_xpos[1][1], 'z': data.site_xpos[1][2]}

                # 使用训练好的模型选择动作（不添加噪声）
                action = self.agent.select_action(state)
                action = action.clip(self.env.action_bound0[0], self.env.action_bound0[1])

                # 执行动作 - 参数顺序与训练时一致
                next_state, reward, done = self.env.step(action, target_init, goal, end_point)

                if step <= 998:
                    total_reward += reward

                # 更新状态
                state = next_state

                # 更新仿真
                time_prev = data.time
                dt = 0.001
                while (data.time - time_prev < 1.0 / 60.0):
                    mj.mj_forward(model, data)
                    mj.mj_step(model, data)

                if done:
                    break

                step += 1

                # 可视化
                if visualize:
                    viewport_width, viewport_height = glfw.get_framebuffer_size(window)
                    viewport = mj.MjrRect(0, 0, viewport_width, viewport_height)

                    mj.mjv_updateScene(model, data, opt, None, cam,
                                       mj.mjtCatBit.mjCAT_ALL.value, scene)
                    mj.mjr_render(viewport, scene, context)

                    glfw.swap_buffers(window)
                    glfw.poll_events()

                    if glfw.window_should_close(window):
                        return

            # 计算最终距离
            final_distance = np.sqrt((goal['x'] - end_point['x'])**2 +
                                   (goal['y'] - end_point['y'])**2 +
                                   (goal['z'] - end_point['z'])**2)

            result = {
                'episode': episode + 1,
                'total_reward': total_reward,
                'steps': step,
                'final_distance': final_distance,
                'end_point': end_point,
                'goal': goal
            }
            results.append(result)

            print(f"📊 回合 {episode + 1} 结果:")
            print(f"   总奖励: {total_reward:.2f}")
            print(f"   步数: {step}")
            print(f"   末端点最终位置: ({end_point['x']:.3f}, {end_point['y']:.3f}, {end_point['z']:.3f})")
            print(f"   目标点位置: ({goal['x']:.3f}, {goal['y']:.3f}, {goal['z']:.3f})")
            print(f"   距离目标点: {final_distance:.3f}m")

            if final_distance < 0.01:  # 1cm内算成功
                print("   ✅ 成功到达目标!")
            else:
                print("   ❌ 未到达目标")

        # 分析结果
        self.analyze_results(results)
        return results

    def analyze_results(self, results):
        """分析结果"""
        print("\n" + "="*60)
        print("📈 测试结果分析")
        print("="*60)

        rewards = [r['total_reward'] for r in results]
        distances = [r['final_distance'] for r in results]
        steps = [r['steps'] for r in results]

        print(f"🎯 奖励统计:")
        print(f"   平均奖励: {np.mean(rewards):.2f}")
        print(f"   最高奖励: {np.max(rewards):.2f}")
        print(f"   最低奖励: {np.min(rewards):.2f}")

        print(f"📏 距离统计:")
        print(f"   平均最终距离: {np.mean(distances)*100:.2f}cm")
        print(f"   最小最终距离: {np.min(distances)*100:.2f}cm")

        print(f"👣 步数统计:")
        print(f"   平均步数: {np.mean(steps):.1f}")

        # 成功率
        success_count = sum(1 for d in distances if d < 0.01)
        success_rate = success_count / len(results) * 100
        print(f"🎆 成功率: {success_rate:.1f}% ({success_count}/{len(results)})")

def main():
    parser = argparse.ArgumentParser(description='UR10e DDPG模型推理验证 - 正确版本')
    parser.add_argument('--model_dir', type=str, default='/home/zar/Downloads/NavRL-main/expur10e.', help='模型文件目录')
    parser.add_argument('--episodes', type=int, default=5, help='测试episode数量')
    parser.add_argument('--no_render', action='store_true', help='关闭渲染')
    parser.add_argument('--gpu_id', type=int, default=0, help='GPU设备ID')

    args = parser.parse_args()

    print("🤖 UR10e DDPG模型推理验证工具 - 正确版本")
    print("📚 基于ur5e_inference.py的正确实现重写")
    print("="*60)

    # 设置设备
    device = 'cpu'
    if torch.cuda.is_available():
        device = f'cuda:{args.gpu_id}'
        torch.cuda.set_device(args.gpu_id)
        print(f"💻 使用GPU {args.gpu_id}: {torch.cuda.get_device_name(args.gpu_id)}")
    else:
        print("💻 使用CPU")

    # 初始化MuJoCo模型
    xml_path = './universal_robots_ur10e/scene.xml'
    dirname = os.path.dirname(os.path.abspath(__file__))
    abspath = os.path.join(dirname, xml_path)
    xml_path = abspath

    global model, data, cam, opt, scene, context, state
    global button_left, button_middle, button_right, lastx, lasty

    model = mj.MjModel.from_xml_path(xml_path)
    data = mj.MjData(model)
    cam = mj.MjvCamera()
    opt = mj.MjvOption()

    # 初始化控制器
    init_controller(model, data)
    mj.set_mjcb_control(controller)

    # 全局变量初始化
    state = np.zeros(6)
    button_left = button_middle = button_right = False
    lastx = lasty = 0

    window = None
    if not args.no_render:
        # 初始化GLFW
        glfw.init()
        window = glfw.create_window(1200, 900, "UR10e DDPG Inference - Correct Version", None, None)
        glfw.make_context_current(window)
        glfw.swap_interval(1)

        # 设置回调函数
        glfw.set_key_callback(window, keyboard)
        glfw.set_cursor_pos_callback(window, mouse_move)
        glfw.set_mouse_button_callback(window, mouse_button)
        glfw.set_scroll_callback(window, scroll)

        # 设置相机和可视化
        mj.mjv_defaultCamera(cam)
        mj.mjv_defaultOption(opt)
        scene = mj.MjvScene(model, maxgeom=10000)
        context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150.value)

        opt.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT] = False
        opt.flags[mj.mjtVisFlag.mjVIS_CONTACTFORCE] = False
        opt.flags[mj.mjtVisFlag.mjVIS_TRANSPARENT] = False

        cam.azimuth = 118.0
        cam.elevation = -52.8
        cam.distance = 2.84
        cam.lookat = np.array([-0.024, 0.011, 0.241])

    # 创建推理对象
    inference = DDPGInference(args.model_dir, device)

    # 运行推理
    try:
        results = inference.run_inference(num_episodes=args.episodes, visualize=not args.no_render)
        print(f"\n🎉 测试完成! 共测试{args.episodes}个episode")

    except KeyboardInterrupt:
        print("\n⚠️  推理被用户中断")
    except Exception as e:
        print(f"\n❌ 推理过程中出现错误: {e}")
    finally:
        if not args.no_render:
            glfw.terminate()

if __name__ == "__main__":
    main()