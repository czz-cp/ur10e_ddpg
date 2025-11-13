#!/usr/bin/env python3
"""
UR10e DDPG模型推理验证脚本 - 真正修复版本
完全按照训练脚本ur10e_DDPG_1_3.py的逻辑，使用相同的MuJoCo实例和状态构建
"""

import numpy as np
import torch
from ur10e_env import envCube
from DDPG import DDPG
import os
import argparse
import mujoco as mj
from mujoco.glfw import glfw

def init_controller(model, data):
    """初始化控制器 - 完全复制自训练脚本"""
    set_torque_servo(model, 0, 1)
    set_torque_servo(model, 1, 1)
    set_torque_servo(model, 2, 1)
    set_torque_servo(model, 3, 1)
    set_torque_servo(model, 4, 1)
    set_torque_servo(model, 5, 1)

def set_torque_servo(model, actuator_no, flag):
    """设置力矩伺服器 - 完全复制自训练脚本"""
    if flag == 0:
        model.actuator_gainprm[actuator_no, 0] = 0
    else:
        model.actuator_gainprm[actuator_no, 0] = 1

def controller(model, data):
    """控制器函数 - 完全复制自训练脚本"""
    # 🔧 关键修复：使用正确的state变量，从外部传入
    # 这里暂时用全局变量，实际使用时会正确传入
    data.ctrl[0] = -3500 * (data.qpos[0] - state[0]) - 100 * (data.qvel[0] - 0)
    data.ctrl[1] = -3500 * (data.qpos[1] - state[1]) - 100 * (data.qvel[1] - 0)
    data.ctrl[2] = -3500 * (data.qpos[2] - state[2]) - 100 * (data.qvel[2] - 0)
    data.ctrl[3] = -3000 * (data.qpos[3] - state[3]) - 100 * (data.qvel[3] - 0)
    data.ctrl[4] = -3000 * (data.qpos[4] - state[4]) - 100 * (data.qvel[4] - 0)
    data.ctrl[5] = -3000 * (data.qpos[5] - state[5]) - 100 * (data.qvel[5] - 0)

def keyboard(window, key, scancode, act, mods):
    """键盘回调函数 - 完全复制自训练脚本"""
    if act == glfw.PRESS and key == glfw.KEY_BACKSPACE:
        mj.mj_resetData(model, data)
        mj.mj_forward(model, data)

class MuJoCoController:
    """MuJoCo控制器类 - 管理控制器状态"""

    def __init__(self):
        self.target_state = np.zeros(6)

    def set_target(self, target_state):
        """设置目标状态"""
        self.target_state = target_state.copy()

    def controller_func(self, model, data):
        """控制器函数 - 完全复制自训练脚本"""
        data.ctrl[0] = -3500 * (data.qpos[0] - self.target_state[0]) - 100 * (data.qvel[0] - 0)
        data.ctrl[1] = -3500 * (data.qpos[1] - self.target_state[1]) - 100 * (data.qvel[1] - 0)
        data.ctrl[2] = -3500 * (data.qpos[2] - self.target_state[2]) - 100 * (data.qvel[2] - 0)
        data.ctrl[3] = -3000 * (data.qpos[3] - self.target_state[3]) - 100 * (data.qvel[3] - 0)
        data.ctrl[4] = -3000 * (data.qpos[4] - self.target_state[4]) - 100 * (data.qvel[4] - 0)
        data.ctrl[5] = -3000 * (data.qpos[5] - self.target_state[5]) - 100 * (data.qvel[5] - 0)

# 全局控制器实例
global_controller = MuJoCoController()

def controller(model, data):
    """全局控制器函数"""
    global_controller.controller_func(model, data)

def init_controller(model, data):
    """初始化控制器 - 完全复制自训练脚本"""
    set_torque_servo(model, 0, 1)
    set_torque_servo(model, 1, 1)
    set_torque_servo(model, 2, 1)
    set_torque_servo(model, 3, 1)
    set_torque_servo(model, 4, 1)
    set_torque_servo(model, 5, 1)

def set_torque_servo(model, actuator_no, flag):
    """设置力矩伺服器 - 完全复制自训练脚本"""
    if flag == 0:
        model.actuator_gainprm[actuator_no, 0] = 0
    else:
        model.actuator_gainprm[actuator_no, 0] = 1

class DDPGInferenceTrulyFixed:
    """DDPG推理类 - 真正修复版本，完全复制训练逻辑"""

    def __init__(self, model_path=None, device='cuda'):
        """初始化推理环境 - 使用与训练完全相同的MuJoCo设置"""
        self.device = device if torch.cuda.is_available() else 'cpu'

        # 🔧 关键修复：完全复制训练脚本的MuJoCo初始化
        xml_path = './universal_robots_ur10e/scene.xml'
        dirname = os.path.dirname(os.path.abspath(__file__))
        xml_path = os.path.join(dirname, xml_path)

        self.model = mj.MjModel.from_xml_path(xml_path)
        self.data = mj.MjData(self.model)

        # 初始化控制器 - 与训练脚本完全一致
        init_controller(self.model, self.data)
        mj.set_mjcb_control(controller)

        # 创建环境 - 使用训练时相同的环境
        self.env = envCube()
        self.state_dim = self.env.state_dim
        self.action_dim = self.env.action_dim

        # 获取动作边界
        max_action = [float(self.env.action_bound0[1]), float(self.env.action_bound1[1]),
                      float(self.env.action_bound2[1]), float(self.env.action_bound3[1]),
                      float(self.env.action_bound4[1]), float(self.env.action_bound5[1])]
        self.max_action = torch.FloatTensor(max_action).to(self.device)

        print(f"🔍 状态维度: {self.state_dim}")
        print(f"🔍 动作维度: {self.action_dim}")
        print(f"🔍 动作边界: [{self.env.action_bound0[0]:.3f}, {self.env.action_bound0[1]:.3f}]")

        # 创建DDPG智能体
        self.agent = DDPG(self.state_dim, self.action_dim, self.max_action)

        # 加载训练好的模型
        if model_path:
            self.load_model(model_path)
        else:
            print("警告：未指定模型路径，使用随机初始化的模型")

    def load_model(self, model_path):
        """加载训练好的模型"""
        try:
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
                return True
            else:
                print(f"❌ 模型文件不存在: {actor_path} 或 {critic_path}")
                return False

        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            return False

    def run_inference(self, num_episodes=5, render=False):
        """运行推理 - 完全复制训练脚本ur10e_DDPG_1_3.py的逻辑"""
        print(f"\n🚀 开始推理，共运行 {num_episodes} 个回合")
        print("🔧 完全复制训练脚本的MuJoCo逻辑和状态构建")

        global state  # 🔧 关键修复：全局state变量用于控制器

        # 初始化渲染
        window = None
        if render:
            glfw.init()
            window = glfw.create_window(1200, 900, "UR10e DDPG Inference - Truly Fixed", None, None)
            glfw.make_context_current(window)
            glfw.swap_interval(1)
            glfw.set_key_callback(window, keyboard)

            # 设置相机 - 完全复制自训练脚本
            cam = mj.MjvCamera()
            mj.mjv_defaultCamera(cam)
            cam.azimuth = 118.00000000000006
            cam.elevation = -52.800000000000004
            cam.distance =  2.840250715599666
            cam.lookat = np.array([ -0.02409581650619193 , 0.010921802046488856 , 0.24125779903848252 ])

            # 设置可视化选项
            opt = mj.MjvOption()
            opt.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT] = False
            opt.flags[mj.mjtVisFlag.mjVIS_CONTACTFORCE] = False
            opt.flags[mj.mjtVisFlag.mjVIS_TRANSPARENT] = False

            scene = mj.MjvScene(self.model, maxgeom=10000)
            context = mj.MjrContext(self.model, mj.mjtFontScale.mjFONTSCALE_150.value)

        results = []

        for episode in range(num_episodes):
            print(f"\n=== Episode {episode + 1}/{num_episodes} ===")

            # 🔧 关键修复：完全复制训练脚本第303行的逻辑
            state = self.env.reset()  # (9,) 前6维=关节角，后3维=目标位置

            print(f"🔍 env.reset()返回:")
            print(f"   关节角: {state[:6]}")
            print(f"   目标位置: {state[6:9]}")

            total_reward = 0
            step = 0
            done = False

            # 🔧 关键修复：完全复制训练脚本第305-317行的逻辑
            # 1. 设置MuJoCo关节位置（与训练第305-307行一致）
            for j in range(6):
                self.data.qpos[j] = state[j]

            # 2. 🔧 关键修复：更新全局控制器状态
            global_controller.set_target(state[:6])

            mj.mj_forward(self.model, self.data)
            mj.mj_step(self.model, self.data)

            # 3. 获取位置信息（与训练第311-312行一致）
            end_point = {'x': self.data.site_xpos[0][0], 'y': self.data.site_xpos[0][1], 'z': self.data.site_xpos[0][2]}
            goal = {'x': self.data.site_xpos[1][0], 'y': self.data.site_xpos[1][1], 'z': self.data.site_xpos[1][2]}

            print(f"🔍 MuJoCo位置信息:")
            print(f"   end_point: ({end_point['x']:.3f}, {end_point['y']:.3f}, {end_point['z']:.3f})")
            print(f"   goal: ({goal['x']:.3f}, {goal['y']:.3f}, {goal['z']:.3f})")

            # 4. 计算距离并构建13维状态（与训练第313-314行完全一致）
            dist4 = np.array([goal['x'] - end_point['x'], goal['y'] - end_point['y'], goal['z'] - end_point['z']])
            state = np.concatenate((state, dist4, [0.]), axis=0)  # 现在是13维

            # 5. 设置target_init（与训练第317行完全一致）
            target_init = [state[6], state[7], state[8]]

            print(f"🔍 构建的13维状态: {state.shape}")
            print(f"   距离向量: {dist4}")
            print(f"   target_init: {target_init}")

            # 推理循环 - 完全按照训练代码第321-348行的逻辑
            while not done and step < 1000:
                # 🔧 关键修复：与训练第322-323行完全一致
                end_point = {'x': self.data.site_xpos[0][0], 'y': self.data.site_xpos[0][1], 'z': self.data.site_xpos[0][2]}
                goal = {'x': self.data.site_xpos[1][0], 'y': self.data.site_xpos[1][1], 'z': self.data.site_xpos[1][2]}

                # 🔧 关键修复：与训练第325-326行完全一致的动作选择（推理时不加噪声）
                raw_action = self.agent.select_action(state)
                action = raw_action  # 推理时不加噪声

                # 🔍 前3步调试
                if step < 3:
                    current_dist = np.sqrt((goal['x']-end_point['x'])**2 + (goal['y']-end_point['y'])**2 + (goal['z']-end_point['z'])**2)
                    print(f"🔍 Step {step}:")
                    print(f"   当前距离: {current_dist:.4f}m")
                    print(f"   动作: {action}")

                # 执行动作 - 参数顺序必须与训练时完全一致（训练第334行）
                next_state, reward, done = self.env.step(action, target_init, goal, end_point)

                if step <= 998:
                    total_reward += reward

                # 更新状态（训练第345行）
                state = next_state

                # 🔧 关键修复：更新MuJoCo关节位置和控制器状态
                for j in range(6):
                    self.data.qpos[j] = state[j]

                # 更新全局控制器状态
                global_controller.set_target(state[:6])

                # 更新仿真（训练第337-342行）
                time_prev = self.data.time
                dt = 0.001
                while (self.data.time - time_prev < 1.0 / 60.0):
                    mj.mj_forward(self.model, self.data)
                    mj.mj_step(self.model, self.data)

                if done:
                    break

                step += 1

                # 每100步显示进展
                if step % 100 == 0:
                    current_dist = np.sqrt((goal['x']-end_point['x'])**2 + (goal['y']-end_point['y'])**2 + (goal['z']-end_point['z'])**2)
                    print(f"   Step {step}: dist={current_dist:.4f}m, reward={reward:.3f}")

                # 渲染
                if render:
                    mj.mjv_updateScene(self.model, self.data, opt, None, cam, mj.mjtCatBit.mjCAT_ALL.value, scene)
                    viewport_width, viewport_height = glfw.get_framebuffer_size(window)
                    viewport = mj.MjrRect(0, 0, viewport_width, viewport_height)
                    mj.mjr_render(viewport, scene, context)
                    glfw.swap_buffers(window)
                    glfw.poll_events()

                    if glfw.window_should_close(window):
                        break

            # 计算最终结果
            final_distance = np.sqrt((goal['x']-end_point['x'])**2 + (goal['y']-end_point['y'])**2 + (goal['z']-end_point['z'])**2)

            result = {
                'episode': episode + 1,
                'total_reward': total_reward,
                'steps': step,
                'final_distance': final_distance
            }
            results.append(result)

            print(f"📊 Episode {episode + 1} 结果:")
            print(f"   总奖励: {total_reward:.2f}")
            print(f"   步数: {step}")
            print(f"   最终距离: {final_distance:.4f}m")

            if final_distance < 0.01:
                print("   ✅ 成功到达目标!")
            else:
                print("   ❌ 未到达目标")

        # 分析结果
        self.analyze_results(results)
        return results

    def analyze_results(self, results):
        """分析结果"""
        print("\n" + "="*60)
        print("📈 测试结果分析 - 真正修复版")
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

        # 成功率（1cm内算成功）
        success_count = sum(1 for d in distances if d < 0.01)
        success_rate = success_count / len(results) * 100
        print(f"🎆 成功率: {success_rate:.1f}% ({success_count}/{len(results)})")

def main():
    parser = argparse.ArgumentParser(description='UR10e DDPG模型推理验证 - 真正修复版')
    parser.add_argument('--model_dir', type=str, default='/home/zar/Downloads/NavRL-main/expur10e.', help='模型文件目录')
    parser.add_argument('--episodes', type=int, default=5, help='测试episode数量')
    parser.add_argument('--render', action='store_true', help='启用渲染')
    parser.add_argument('--gpu_id', type=int, default=0, help='GPU设备ID')

    args = parser.parse_args()

    print("🤖 UR10e DDPG模型推理验证工具 - 真正修复版")
    print("🔧 完全复制训练脚本逻辑，解决双MuJoCo问题")
    print("="*60)

    # 设置设备
    device = 'cpu'
    if torch.cuda.is_available():
        device = f'cuda:{args.gpu_id}'
        torch.cuda.set_device(args.gpu_id)
        print(f"💻 使用GPU {args.gpu_id}: {torch.cuda.get_device_name(args.gpu_id)}")
    else:
        print("💻 使用CPU")

    # 🔧 关键修复：全局变量声明
    global model, data

    # 创建推理对象
    inference = DDPGInferenceTrulyFixed(args.model_dir, device)
    model = inference.model
    data = inference.data

    inference.agent.actor = inference.agent.actor.to(device)
    inference.agent.critic = inference.agent.critic.to(device)
    inference.device = device

    # 运行推理
    try:
        results = inference.run_inference(num_episodes=args.episodes, render=args.render)
        print(f"\n🎉 测试完成! 共测试{args.episodes}个episode")

    except KeyboardInterrupt:
        print("\n⚠️  推理被用户中断")
    except Exception as e:
        print(f"\n❌ 推理过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
    finally:
        if args.render and 'window' in locals() and window:
            glfw.terminate()

if __name__ == "__main__":
    main()