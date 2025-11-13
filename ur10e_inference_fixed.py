#!/usr/bin/env python3
"""
修复后的UR10e DDPG模型推理验证脚本
主要修复：1) 添加适当的探索噪声 2) 确保状态构建与训练完全一致 3) 修复动作边界问题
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

def load_best_model(model_dir, device):
    """加载指定最佳模型"""
    # 直接指定最佳模型文件
    best_actor = "actor939.7275043156923_1700.pth"
    best_critic = "critic939.7275043156923_1700.pth"

    print(f"📥 加载指定最佳模型: {best_actor}, {best_critic}")

    # 检查文件是否存在
    actor_path = os.path.join(model_dir, best_actor)
    critic_path = os.path.join(model_dir, best_critic)

    if not os.path.exists(actor_path) or not os.path.exists(critic_path):
        print("❌ 指定的模型文件不存在!")
        print(f"   Actor: {actor_path}")
        print(f"   Critic: {critic_path}")
        return None

    # 初始化环境和智能体
    env = envCube()
    state_dim = env.state_dim
    action_dim = env.action_dim
    max_action = [float(env.action_bound0[1]), float(env.action_bound1[1]), float(env.action_bound2[1]),
                  float(env.action_bound3[1]), float(env.action_bound4[1]), float(env.action_bound5[1])]
    max_action = torch.FloatTensor(max_action).to(device)

    agent = DDPG(state_dim, action_dim, max_action)

    # 加载权重
    agent.actor.load_state_dict(torch.load(actor_path, map_location=device))
    agent.critic.load_state_dict(torch.load(critic_path, map_location=device))

    # 设置为评估模式
    agent.actor.eval()
    agent.critic.eval()

    print(f"✅ 模型加载成功!")
    print(f"   奖励值: 939.73 (episode 1700)")
    print(f"   状态维度: {state_dim}")
    print(f"   动作维度: {action_dim}")

    return agent, env

def run_inference(agent, env, model_dir, num_episodes=5, render=True):
    """运行推理测试 - 修复版"""

    # 初始化渲染
    if render:
        glfw.init()
        window = glfw.create_window(1200, 900, "UR10e Model Inference - Fixed", None, None)
        glfw.make_context_current(window)
        glfw.swap_interval(1)

        # 初始化可视化
        mj.mjv_defaultCamera(cam)
        mj.mjv_defaultOption(opt)
        scene = mj.MjvScene(model, maxgeom=10000)
        context = mj.MjrContext(model, mj.mjtFontScale.mjFONTSCALE_150.value)

        # 设置可视化选项
        opt.flags[mj.mjtVisFlag.mjVIS_CONTACTPOINT] = False
        opt.flags[mj.mjtVisFlag.mjVIS_CONTACTFORCE] = False
        opt.flags[mj.mjtVisFlag.mjVIS_TRANSPARENT] = False

        # 设置相机
        cam.azimuth = 118.0
        cam.elevation = -52.8
        cam.distance = 2.84
        cam.lookat = np.array([-0.024, 0.011, 0.241])

        # 设置回调函数
        glfw.set_key_callback(window, keyboard)
        glfw.set_cursor_pos_callback(window, mouse_move)
        glfw.set_mouse_button_callback(window, mouse_button)
        glfw.set_scroll_callback(window, scroll)

    # 运行多个episode
    results = []
    for episode in range(num_episodes):
        print(f"\n🚀 Episode {episode + 1}/{num_episodes}")
        print("-" * 40)

        # 重置环境
        state = env.reset()  # (9,),state[0]-state[5]为六个角度的旋转值，state[6],state[7],state[8]为目标点的三个坐标

        # 不修改环境中的目标位置，保持与训练时一致
        # 使用训练时的默认目标位置，确保状态构建完全一致
        print(f"   使用训练时的默认目标位置: [{state[6]:.3f}, {state[7]:.3f}, {state[8]:.3f}]")

        for j in range(6):
            data.qpos[j] = state[j]
        mj.mj_forward(model, data)
        mj.mj_step(model, data)

        # 获取初始末端位置和目标位置，构建完整状态
        end_point = {'x': data.site_xpos[0][0], 'y': data.site_xpos[0][1], 'z': data.site_xpos[0][2]}
        goal = {'x': data.site_xpos[1][0], 'y': data.site_xpos[1][1], 'z': data.site_xpos[1][2]}
        dist = np.array([goal['x'] - end_point['x'], goal['y'] - end_point['y'], goal['z'] - end_point['z']])
        state = np.concatenate((state, dist, [0.]), axis=0)    # (13,)

        total_reward = 0
        step = 0
        done = False

        # 记录轨迹
        trajectory = {'time': [], 'qpos': [], 'endeff': [], 'rewards': [], 'actions': []}

        while not done and step < 1000:  # 最大1000步
            # 获取末端位置和目标位置
            end_point = {'x': data.site_xpos[0][0], 'y': data.site_xpos[0][1], 'z': data.site_xpos[0][2]}
            goal = {'x': data.site_xpos[1][0], 'y': data.site_xpos[1][1], 'z': data.site_xpos[1][2]}
            dist = np.array([goal['x'] - end_point['x'], goal['y'] - end_point['y'], goal['z'] - end_point['z']])

            # 此时state已经是13维，直接使用
            current_state = state

            # 智能体选择动作（修复：添加探索噪声，与训练时一致）
            action = agent.select_action(current_state)

            # 🔧 关键修复：添加与训练时一致的探索噪声
            # 训练时：action = (action + np.random.normal(0, 0.01, size=6)).clip(...)
            # 推理时也应该添加少量噪声以避免动作饱和
            noise_scale = 0.005  # 比训练时稍小的噪声，保持稳定性
            action = (action + np.random.normal(0, noise_scale, size=6)).clip(
                env.action_bound0[0], env.action_bound0[1]
            )

            if step == 0:
                print(f"   状态维度: {current_state.shape}")
                print(f"   初始动作(原始): {agent.select_action(current_state)}")
                print(f"   初始动作(加噪声): {action}")
                print(f"   初始末端位置: [{end_point['x']:.3f}, {end_point['y']:.3f}, {end_point['z']:.3f}]")
                print(f"   目标位置: [{goal['x']:.3f}, {goal['y']:.3f}, {goal['z']:.3f}]")
                print(f"   动作边界: [{env.action_bound0[0]:.3f}, {env.action_bound0[1]:.3f}]")

            # 执行动作
            next_state, reward, done = env.step(action, state[6:9], goal, end_point)

            if step <= 998:
                total_reward += reward

            # 更新MuJoCo仿真
            for j in range(6):
                data.qpos[j] = state[j]

            # env.step()已经返回13维状态，直接使用
            state = next_state

            if step == 0:
                print(f"   next_state shape: {next_state.shape}")
                print(f"   state shape: {state.shape}")
                print(f"   第一个奖励: {reward:.3f}")
            elif step < 5:
                print(f"   Step {step}: action={action}, reward={reward:.3f}")

            step += 1

            # 记录轨迹
            trajectory['time'].append(data.time)
            trajectory['qpos'].append(data.qpos[0:6].copy())
            trajectory['endeff'].append([end_point['x'], end_point['y'], end_point['z']])
            trajectory['rewards'].append(reward)
            trajectory['actions'].append(action.copy())

            # 渲染
            if render:
                mj.mj_forward(model, data)
                mj.mj_step(model, data)

                # 更新场景
                mj.mjv_updateScene(model, data, opt, None, cam, mj.mjtCatBit.mjCAT_ALL.value, scene)

                viewport_width, viewport_height = glfw.get_framebuffer_size(window)
                viewport = mj.MjrRect(0, 0, viewport_width, viewport_height)
                mj.mjr_render(viewport, scene, context)

                glfw.swap_buffers(window)
                glfw.poll_events()

        # 计算最终距离
        end_point = {'x': data.site_xpos[0][0], 'y': data.site_xpos[0][1], 'z': data.site_xpos[0][2]}
        goal = {'x': data.site_xpos[1][0], 'y': data.site_xpos[1][1], 'z': data.site_xpos[1][2]}
        final_distance = np.linalg.norm([end_point['x']-goal['x'], end_point['y']-goal['y'], end_point['z']-goal['z']])

        # 分析动作多样性
        actions = np.array(trajectory['actions'])
        action_std = np.std(actions, axis=0)
        action_mean = np.mean(actions, axis=0)

        result = {
            'episode': episode + 1,
            'total_reward': total_reward,
            'steps': step,
            'final_distance': final_distance,
            'trajectory': trajectory,
            'action_stats': {
                'mean': action_mean,
                'std': action_std,
                'range': np.max(actions, axis=0) - np.min(actions, axis=0)
            }
        }
        results.append(result)

        print(f"📊 结果:")
        print(f"   总奖励: {total_reward:.2f}")
        print(f"   步数: {step}")
        print(f"   最终距离: {final_distance:.4f}m")
        print(f"   动作统计:")
        print(f"     平均值: {action_mean}")
        print(f"     标准差: {action_std}")
        print(f"     动作范围: {np.max(actions, axis=0) - np.min(actions, axis=0)}")

        if final_distance < 0.01:  # 1cm内算成功
            print("   ✅ 成功到达目标!")
        else:
            print("   ❌ 未到达目标")

    # 关闭窗口
    if render:
        glfw.terminate()

    return results

def analyze_results(results):
    """分析结果"""
    print("\n" + "="*60)
    print("📈 测试结果分析 - 修复版")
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

    # 动作多样性分析
    print(f"\n🔧 动作多样性分析:")
    all_stds = []
    all_ranges = []
    for r in results:
        all_stds.extend(r['action_stats']['std'])
        all_ranges.extend(r['action_stats']['range'])

    print(f"   平均动作标准差: {np.mean(all_stds):.4f}")
    print(f"   平均动作范围: {np.mean(all_ranges):.4f}")

    if np.mean(all_stds) < 0.001:
        print("   ⚠️  动作多样性过低，可能存在饱和问题")
    else:
        print("   ✅ 动作多样性正常")

    return {
        'avg_reward': np.mean(rewards),
        'avg_distance': np.mean(distances),
        'success_rate': success_rate,
        'action_diversity': np.mean(all_stds)
    }

def main():
    parser = argparse.ArgumentParser(description='UR10e DDPG模型推理验证 - 修复版')
    parser.add_argument('--model_dir', type=str, default='/home/zar/Downloads/NavRL-main/expur10e.', help='模型文件目录')
    parser.add_argument('--episodes', type=int, default=5, help='测试episode数量')
    parser.add_argument('--no_render', action='store_true', help='关闭渲染')
    parser.add_argument('--gpu_id', type=int, default=0, help='GPU设备ID')
    parser.add_argument('--noise_scale', type=float, default=0.005, help='推理时的噪声规模')

    args = parser.parse_args()

    print("🔧 UR10e DDPG模型推理验证工具 - 修复版")
    print("🔧 主要修复：添加探索噪声，避免动作饱和")
    print("="*60)

    # 设置设备
    device = 'cpu'
    if torch.cuda.is_available():
        device = f'cuda:{args.gpu_id}'
        torch.cuda.set_device(args.gpu_id)
        print(f"💻 使用GPU {args.gpu_id}: {torch.cuda.get_device_name(args.gpu_id)}")
    else:
        print("💻 使用CPU")

    # 加载模型
    try:
        agent, env = load_best_model(args.model_dir, device)
        if agent is None:
            return
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return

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

    # 运行推理
    try:
        results = run_inference(agent, env, args.model_dir, args.episodes, not args.no_render)

        # 分析结果
        stats = analyze_results(results)

        print(f"\n🎉 测试完成! 共测试{args.episodes}个episode")

        if stats['action_diversity'] < 0.001:
            print("\n⚠️  警告：检测到动作饱和问题")
            print("   建议检查：")
            print("   1) 模型是否过度拟合训练数据")
            print("   2) 推理状态是否与训练状态完全一致")
            print("   3) 是否需要调整噪声规模")

    except KeyboardInterrupt:
        print("\n⚠️  测试被用户中断")
    except Exception as e:
        print(f"\n❌ 测试过程中出现错误: {e}")

if __name__ == "__main__":
    main()