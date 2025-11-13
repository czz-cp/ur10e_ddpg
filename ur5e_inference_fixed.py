#!/usr/bin/env python3
"""
UR10e DDPG模型推理验证脚本 - 修复版本
完全移除全局MuJoCo，只使用envCube内部的仿真
"""

import numpy as np
import torch
from ur10e_env import envCube
from DDPG import DDPG
import os
import argparse

class DDPGInferenceFixed:
    """DDPG推理类 - 修复版，只使用envCube内部仿真"""

    def __init__(self, model_path=None, device='cuda'):
        """初始化推理环境"""
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.env = envCube()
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
            # 直接指定UR10e最佳模型文件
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

    def run_inference(self, num_episodes=5):
        """运行推理 - 完全基于envCube"""
        print(f"\n🚀 开始推理，共运行 {num_episodes} 个回合")
        print("🔧 使用envCube内部仿真，不使用额外MuJoCo")

        results = []

        for episode in range(num_episodes):
            print(f"\n=== Episode {episode + 1}/{num_episodes} ===")

            # 1. 完全照训练代码重置环境
            state = self.env.reset()  # (9,) 前6维=关节角，后3维=目标位置

            print(f"🔍 初始状态:")
            print(f"   关节角度: {state[:6]}")
            print(f"   目标位置: {state[6:9]}")

            # 2. 按训练代码模式构建13维状态
            # 注意：这里需要从env内部获取末端位置，而不是外部MuJoCo

            # 如果env有方法获取当前末端位置，就用它
            # 如果没有，我们需要确保env.step()内部会正确计算

            total_reward = 0
            step = 0
            done = False

            # 3. 按训练代码进行推理循环
            while not done and step < 1000:
                # 选择动作（推理时不加噪声）
                raw_action = self.agent.select_action(state)
                action = raw_action  # 推理时直接使用网络输出

                # 🔍 前3步调试信息
                if step < 3:
                    print(f"🔍 Step {step}:")
                    print(f"   状态: {state}")
                    print(f"   动作: {action}")

                # 执行动作 - 完全按照训练时的参数
                # 注意：训练时env.step的参数顺序需要确认
                next_state, reward, done = self.env.step(action)  # 如果有额外参数，按训练时添加

                total_reward += reward
                state = next_state
                step += 1

                # 🔍 显示进展
                if step % 100 == 0 or step < 10:
                    print(f"   Step {step}: reward={reward:.3f}, done={done}")

            # 4. 记录结果
            result = {
                'episode': episode + 1,
                'total_reward': total_reward,
                'steps': step
            }
            results.append(result)

            print(f"📊 Episode {episode + 1} 结果:")
            print(f"   总奖励: {total_reward:.2f}")
            print(f"   步数: {step}")

        # 5. 分析结果
        self.analyze_results(results)
        return results

    def analyze_results(self, results):
        """分析结果"""
        print("\n" + "="*60)
        print("📈 测试结果分析 - 修复版")
        print("="*60)

        rewards = [r['total_reward'] for r in results]
        steps = [r['steps'] for r in results]

        print(f"🎯 奖励统计:")
        print(f"   平均奖励: {np.mean(rewards):.2f}")
        print(f"   最高奖励: {np.max(rewards):.2f}")
        print(f"   最低奖励: {np.min(rewards):.2f}")

        print(f"👣 步数统计:")
        print(f"   平均步数: {np.mean(steps):.1f}")
        print(f"   最长步数: {np.max(steps)}")
        print(f"   最短步数: {np.min(steps)}")

        # 简单的成功判断（奖励>0算成功）
        success_count = sum(1 for r in rewards if r > 0)
        success_rate = success_count / len(results) * 100
        print(f"🎆 简单成功率: {success_rate:.1f}% ({success_count}/{len(results)})")

def main():
    parser = argparse.ArgumentParser(description='UR10e DDPG模型推理验证 - 修复版')
    parser.add_argument('--model_dir', type=str, default='/home/zar/Downloads/NavRL-main/expur10e.', help='模型文件目录')
    parser.add_argument('--episodes', type=int, default=5, help='测试episode数量')
    parser.add_argument('--gpu_id', type=int, default=0, help='GPU设备ID')

    args = parser.parse_args()

    print("🤖 UR10e DDPG模型推理验证工具 - 修复版")
    print("🔧 只使用envCube内部仿真，移除全局MuJoCo")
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
    inference = DDPGInferenceFixed(args.model_dir, device)
    inference.agent.actor = inference.agent.actor.to(device)
    inference.agent.critic = inference.agent.critic.to(device)
    inference.device = device

    # 运行推理
    try:
        results = inference.run_inference(num_episodes=args.episodes)
        print(f"\n🎉 测试完成! 共测试{args.episodes}个episode")

    except KeyboardInterrupt:
        print("\n⚠️  推理被用户中断")
    except Exception as e:
        print(f"\n❌ 推理过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()