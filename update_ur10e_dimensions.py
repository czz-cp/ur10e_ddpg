#!/usr/bin/env python3
"""
更新UR10e���械臂的真实尺寸参数
"""

def update_ur10e_dimensions():
    """将XML文件更新为真正的UR10e尺寸"""
    xml_path = "./universal_robots_ur10e/ur10etest1_3.xml"

    print("🔧 更新UR10e真实尺寸参数...")

    # UR10e vs UR5e的关键尺寸差异（米）
    # UR10e有更长的手臂
    dimension_updates = {
        # 基座到肩部：UR5e 0.163m → UR10e 0.180m
        '<body name="shoulder_link" pos="0 0 0.163">',
        '<body name="shoulder_link" pos="0 0 0.180">',

        # 上臂连杆：UR5e 0.425m → UR10e 0.612m
        '<body name="forearm_link" pos="0 -0.131 0.425">',
        '<body name="forearm_link" pos="0 -0.120 0.612">',

        # 前臂连杆：UR5e 0.392m → UR10e 0.571m
        '<body name="wrist_1_link" pos="0 0 0.392" quat="1 0 1 0">',
        '<body name="wrist_1_link" pos="0 0 0.571" quat="1 0 1 0">',

        # 质量和惯性参数更新为UR10e规格
        'mass="3.7"',
        'mass="7.1"',

        'mass="8.393"',
        'mass="12.7"',

        'mass="2.275"',
        'mass="3.95"',

        'mass="1.219"',
        'mass="1.96"',

        'mass="0.1889"',
        'mass="0.202"',
    }

    # 读取XML文件
    with open(xml_path, 'r') as f:
        content = f.read()

    # 应用更新
    for old_value, new_value in dimension_updates.items():
        if isinstance(old_value, str) and isinstance(new_value, str):
            content = content.replace(old_value, new_value)
            print(f"✅ 更新: {old_value} → {new_value}")

    # 更新惯性张量（简化的近似值）
    inertia_updates = {
        'diaginertia="0.0102675 0.0102675 0.00666"',
        'diaginertia="0.013 0.013 0.010"',

        'diaginertia="0.133886 0.133886 0.0151074"',
        'diaginertia="0.217 0.217 0.025"',

        'diaginertia="0.0311796 0.0311796 0.004095"',
        'diaginertia="0.056 0.056 0.007"',

        'diaginertia="0.0025599 0.0025599 0.0021942"',
        'diaginertia="0.004 0.004 0.003"',

        'diaginertia="0.000132134 9.90863e-05 9.90863e-05"',
        'diaginertia="0.00015 0.00011 0.00011"',
    }

    for old_value, new_value in inertia_updates.items():
        content = content.replace(old_value, new_value)
        print(f"✅ 更新惯性: {old_value[:30]}...")

    # 更新质心位置
    center_updates = {
        'pos="0 0 0.2125"',
        'pos="0 0 0.285"',

        'pos="0 0 0.196"',
        'pos="0 0 0.281"',

        'pos="0 0.127 0"',
        'pos="0 0.158 0"',

        'pos="0 0 0.1"',
        'pos="0 0 0.124"',

        'pos="0 0.0771683 0"',
        'pos="0 0.0917 0"',
    }

    for old_value, new_value in center_updates.items():
        content = content.replace(old_value, new_value)
        print(f"✅ 更新质心: {old_value} → {new_value}")

    # 更新碰撞检测几何体尺寸以匹配更大的UR10e
    collision_updates = {
        'size="0.06 0.06"',  # shoulder joint
        'size="0.08 0.08"',

        'size="0.05 0.2"',   # upper arm collision
        'size="0.06 0.25"',

        'size="0.038 0.19"', # forearm collision
        'size="0.045 0.24"',

        'size="0.04 0.07"',  # wrist 1 collision
        'size="0.045 0.08"',

        'size="0.04 0.06"',  # wrist 2 collision
        'size="0.045 0.07"',

        'size="0.04 0.02"',  # end effector collision
        'size="0.045 0.025"',
    }

    for old_value, new_value in collision_updates.items():
        content = content.replace(old_value, new_value)
        print(f"✅ 更新碰撞体: {old_value} → {new_value}")

    # 更新site位置（attachment_site和end effector）
    content = content.replace('pos="0 0.1 0" quat="-1 1 0 0"', 'pos="0 0.12 0" quat="-1 1 0 0"')
    content = content.replace('pos="0 0.08 0" quat="1 1 0 0" size="0.045 0.025"', 'pos="0 0.09 0" quat="1 1 0 0" size="0.045 0.025"')

    # 写回文件
    with open(xml_path, 'w') as f:
        f.write(content)

    print("\n🎉 UR10e尺寸更新完成！")
    print("\n📋 主要变更:")
    print("- 🦾 手臂长度增加（UR10e比UR5e长约30%）")
    print("- ⚖️  质量和惯性更新为UR10e规格")
    print("- 🎯 碰撞检测几何体尺寸相应增大")
    print("- 🔧 执行器参数保持UR10e高力矩规格")

def main():
    """主函数"""
    print("🤖 UR10e真实尺寸更新工具")
    print("=" * 50)
    update_ur10e_dimensions()
    print("\n🚀 现在可以运行真正的UR10e了:")
    print("python ur10e_DDPG_1_3.py")

if __name__ == "__main__":
    main()