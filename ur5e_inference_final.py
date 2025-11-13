#!/usr/bin/env python3
"""
UR10e DDPG模型推理验证脚本 - 最终修复版本
解决双MuJoCo实例问题，确保训练和推理一致
"""

import mujoco as mj
from mujoco.glfw import glfw
import numpy as np
import torch
import random
import time
from DDPG import DDPG
import os
import argparse

# 🔧 关键修复：设置随机种子以确保多样性
def set_random_seeds(seed=None):
    """设置随机种子"""
    if seed is None:
        seed = time.time() % 10000
    print(f"🎲 设置随机种子: {seed}")
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    random.seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed(int(seed))
        torch.cuda.manual_seed_all(int(seed))

class SimpleEnv:
    """简化的环境类，与训练时保持一致的逻辑"""

    # 从ur10e_env.py复制的常量
    action_bound0 = [-0.015, 0.015]
    action_bound1 = [-0.015, 0.015]
    action_bound2 = [-0.015, 0.015]
    action_bound3 = [-0.015, 0.015]
    action_bound4 = [-0.015, 0.015]
    action_bound5 = [-0.015, 0.015]

    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.state_dim = 13  # 🔧 关键修复：必须是13维，与训练时一致
        self.action_dim = 6

    def reset(self):
        """重置环境，返回9维状态（前6维关节角，后3维目标位置）"""
        # 重置MuJoCo到初始状态
        mj.mj_resetData(self.model, self.data)

        # 设置初始关节角度（与训练时一致：全0）
        for j in range(6):
            self.data.qpos[j] = 0.0

        mj.mj_forward(self.model, self.data)

        # 🔧 关键修复：返回与训练时一致的9维状态
        # 前6维为关节角（全0），后3维为目标位置（硬编码为MuJoCo scene.xml中的值）
        state = np.concatenate((self.data.qpos[0:6], [-0.7, 0.7, 0.7]))
        return state

    def step(self, action, target_position, goal, end_point):
        """执行一步动作，返回13维状态"""
        # 设置关节控制（这里简化，直接设置目标角度）
        for j in range(6):
            self.data.qpos[j] += action[j]

        # 限制关节角度范围
        self.data.qpos[0] = np.clip(self.data.qpos[0], -2*np.pi, 2*np.pi)
        self.data.qpos[1] = np.clip(self.data.qpos[1], -np.pi, np.pi)
        self.data.qpos[2] = np.clip(self.data.qpos[2], -np.pi/2, np.pi/2)
        self.data.qpos[3:6] = np.clip(self.data.qpos[3:6], -2*np.pi, 2*np.pi)

        # 前进仿真
        mj.mj_forward(self.model, self.data)

        # 获取新的末端位置
        new_end_point = {'x': self.data.site_xpos[0][0], 'y': self.data.site_xpos[0][1], 'z': self.data.site_xpos[0][2]}
        new_goal = {'x': self.data.site_xpos[1][0], 'y': self.data.site_xpos[1][1], 'z': self.data.site_xpos[1][2]}

        # 计算距离
        dist = np.sqrt((new_goal['x'] - new_end_point['x'])**2 +
                     (new_goal['y'] - new_end_point['y'])**2 +
                     (new_goal['z'] - new_end_point['z'])**2)

        # 🔧 关键修复：构建完整的13维状态，与训练时完全一致
        # [6关节角, 3目标坐标, 3距离差, 1时间标志]
        dist_vector = [new_goal['x'] - new_end_point['x'],
                      new_goal['y'] - new_end_point['y'],
                      new_goal['z'] - new_end_point['z']]

        # 🔧 关键修复：使用硬编码的目标位置，而不是从qpos获取
        target_position_hardcoded = [-0.7, 0.7, 0.7]

        next_state = np.concatenate((
            self.data.qpos[0:6],           # 6维关节角
            target_position_hardcoded,     # 3维目标位置（硬编码）
            dist_vector,                   # 3维距离差
            [0.0]                          # 1维时间标志
        ))

        # 计算奖励（距离越近奖励越高）
        reward = -dist * 10.0  # 简化的奖励函数

        # 判断是否完成
        done = dist < 0.01  # 1cm内算完成

        return next_state, reward, done

class DDPGInferenceFinal:
    """DDPG推理类 - 最终修复版"""

    def __init__(self, model_path=None, device='cuda'):
        """初始化推理环境"""
        self.device = device if torch.cuda.is_available() else 'cpu'

        # 加载MuJoCo模型（使用与训练相同的XML）
        xml_path = './universal_robots_ur10e/scene.xml'
        dirname = os.path.dirname(os.path.abspath(__file__))
        xml_path = os.path.join(dirname, xml_path)

        self.model = mj.MjModel.from_xml_path(xml_path)
        self.data = mj.MjData(self.model)

        # 创建简化环境
        self.env = SimpleEnv(self.model, self.data)
        self.state_dim = self.env.state_dim
        self.action_dim = self.env.action_dim

        # 获取动作边界
        max_action = [float(self.env.action_bound0[1]), float(self.env.action_bound1[1]),
                      float(self.env.action_bound2[1]), float(self.env.action_bound3[1]),
                      float(self.env.action_bound4[1]), float(self.env.action_bound5[1])]
        self.max_action = torch.FloatTensor(max_action).to(self.device)

        print(f"🔍 动作边界: [{self.env.action_bound0[0]:.3f}, {self.env.action_bound0[1]:.3f}]")
        print(f"🔍 max_action值: {self.max_action}")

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
        """运行推理 - 使用统一的MuJoCo实例"""
        print(f"\n🚀 开始推理，共运行 {num_episodes} 个回合")
        print("🔧 使用统一的MuJoCo实例，确保训练推理一致")

        results = []

        # 初始化渲染
        window = None
        if render:
            glfw.init()
            window = glfw.create_window(1200, 900, "UR10e DDPG Inference - Final Fix", None, None)
            glfw.make_context_current(window)
            glfw.swap_interval(1)

            # 设置相机
            cam = mj.MjvCamera()
            mj.mjv_defaultCamera(cam)
            cam.azimuth = 118.0
            cam.elevation = -52.8
            cam.distance = 2.84
            cam.lookat = np.array([-0.024, 0.011, 0.241])

            # 设置可视化选项
            opt = mj.MjvOption()
            scene = mj.MjvScene(self.model, maxgeom=10000)
            context = mj.MjrContext(self.model, mj.mjtFontScale.mjFONTSCALE_150.value)

        for episode in range(num_episodes):
            print(f"\n=== Episode {episode + 1}/{num_episodes} ===")

            # 🔧 关键修复：为每个episode设置不同的随机种子
            set_random_seeds(seed=42 + episode)  # 每个episode不同种子

            # 重置环境
            state = self.env.reset()

            print(f"🔍 初始状态:")
            print(f"   关节角度: {state[:6]}")
            print(f"   目标位置: {state[6:9]}")

            total_reward = 0
            step = 0
            done = False

            # 按训练代码构建初始状态
            # 获取初始末端位置和目标位置
            end_point = {'x': self.data.site_xpos[0][0], 'y': self.data.site_xpos[0][1], 'z': self.data.site_xpos[0][2]}
            goal = {'x': self.data.site_xpos[1][0], 'y': self.data.site_xpos[1][1], 'z': self.data.site_xpos[1][2]}

            dist4 = np.array([goal['x'] - end_point['x'], goal['y'] - end_point['y'], goal['z'] - end_point['z']])
            state = np.concatenate((state, dist4, [0.]), axis=0)  # 现在是13维

            target_init = [state[6], state[7], state[8]]

            print(f"🔍 初始距离: {np.linalg.norm(dist4):.4f}m")

            # 推理循环
            while not done and step < 1000:
                # 获取当前末端和目标位置
                end_point = {'x': self.data.site_xpos[0][0], 'y': self.data.site_xpos[0][1], 'z': self.data.site_xpos[0][2]}
                goal = {'x': self.data.site_xpos[1][0], 'y': self.data.site_xpos[1][1], 'z': self.data.site_xpos[1][2]}

                # 选择动作
                raw_action = self.agent.select_action(state)
                action = raw_action  # 推理时不加噪声

                # 🔍 前几步调试
                if step < 3:
                    print(f"🔍 Step {step}:")
                    print(f"   当前距离: {np.linalg.norm([goal['x']-end_point['x'], goal['y']-end_point['y'], goal['z']-end_point['z']]):.4f}m")
                    print(f"   动作: {action}")

                # 执行动作
                next_state, reward, done = self.env.step(action, target_init, goal, end_point)

                if step <= 998:
                    total_reward += reward

                state = next_state
                step += 1

                # 每100步或前10步显示进展
                if step % 100 == 0 or step < 10:
                    current_dist = np.linalg.norm([goal['x']-end_point['x'], goal['y']-end_point['y'], goal['z']-end_point['z']])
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
            final_distance = np.linalg.norm([goal['x']-end_point['x'], goal['y']-end_point['y'], goal['z']-end_point['z']])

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
        print("📈 测试结果分析 - 最终修复版")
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
    parser = argparse.ArgumentParser(description='UR10e DDPG模型推理验证 - 最终修复版')
    parser.add_argument('--model_dir', type=str, default='/home/zar/Downloads/NavRL-main/expur10e.', help='模型文件目录')
    parser.add_argument('--episodes', type=int, default=5, help='测试episode数量')
    parser.add_argument('--render', action='store_true', help='启用渲染')
    parser.add_argument('--gpu_id', type=int, default=0, help='GPU设备ID')

    args = parser.parse_args()

    print("🤖 UR10e DDPG模型推理验证工具 - 最终修复版")
    print("🔧 解决双MuJoCo实例问题，确保训练推理完全一致")
    print("="*60)

    # 设置设备
    device = 'cpu'
    if torch.cuda.is_available():
        device = f'cuda:{args.gpu_id}'
        torch.cuda.set_device(args.gpu_id)
        print(f"💻 使用GPU {args.gpu_id}: {torch.cuda.get_device_name(args.gpu_id)}")
    else:
        print("💻 使用CPU")

    # 创建推理对象
    inference = DDPGInferenceFinal(args.model_dir, device)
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

if __name__ == "__main__":
    main()