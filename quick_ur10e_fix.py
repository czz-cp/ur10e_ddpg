#!/usr/bin/env python3
"""
快速修复UR10e XML错误
"""

import os

def quick_fix():
    """基于UR5e创建稳定的UR10e XML"""
    print("🔧 快速修复UR10e XML错误...")

    # 从UR5e XML开始
    ur5e_xml = "./universal_robots_ur5e/ur5etest1_3.xml"
    ur10e_xml = "./universal_robots_ur10e/ur10etest1_3.xml"

    if not os.path.exists(ur5e_xml):
        print(f"❌ 找不到UR5e XML: {ur5e_xml}")
        return False

    # 读取UR5e XML
    with open(ur5e_xml, 'r') as f:
        content = f.read()

    # 基础转换
    content = content.replace('<mujoco model="ur5e">', '<mujoco model="ur10e">')

    # 只修改最基本的参数，避免复杂替换
    # 质量
    content = content.replace('mass="3.7"', 'mass="7.1"')      # 肩部
    content = content.replace('mass="8.393"', 'mass="12.7"')  # 上臂
    content = content.replace('mass="2.275"', 'mass="3.95"')  # 前臂
    content = content.replace('mass="1.219"', 'mass="1.96"')  # 手腕1/2
    content = content.replace('mass="0.1889"', 'mass="0.202"') # 手腕3

    # 更长的连杆（调整这些值以匹配UR10e网格）
    content = content.replace('pos="0 -0.131 0.425">', 'pos="0 -0.131 0.525">')
    content = content.replace('pos="0 0 0.392"', 'pos="0 0 0.492"')

    # 执行器参数
    content = content.replace('forcerange="-150 150"', 'forcerange="-330 330"')
    content = content.replace('forcerange="-28 28"', 'forcerange="-56 56"')
    content = content.replace('ctrlrange="-150 150"', 'ctrlrange="-330 330"')
    content = content.replace('ctrlrange="-28 28"', 'ctrlrange="-56 56"')

    # 控制增益
    content = content.replace('kp="3500"', 'kp="4000"')
    content = content.replace('kp="3000"', 'kp="3500"')

    # 写入文件
    with open(ur10e_xml, 'w') as f:
        f.write(content)

    print("✅ 创建了稳定的UR10e XML")

    # 验证文件
    try:
        import xml.etree.ElementTree as ET
        tree = ET.parse(ur10e_xml)
        print("✅ XML文件语法正确")
        return True
    except Exception as e:
        print(f"❌ XML错误: {e}")
        return False

def check_files():
    """检查必要文件是否存在"""
    print("🔍 检查文件...")

    files_to_check = [
        "./universal_robots_ur5e/ur5etest1_3.xml",
        "./universal_robots_ur10e/assets/upperarm_0.obj",
        "./universal_robots_ur10e/ur10etest1_3.xml"
    ]

    for file_path in files_to_check:
        if os.path.exists(file_path):
            size = os.path.getsize(file_path)
            print(f"✅ {file_path}: {size} bytes")
        else:
            print(f"❌ {file_path}: 不存在")

if __name__ == "__main__":
    check_files()
    print()
    if quick_fix():
        print("\n🎯 快速修复完成！")
        print("🚀 现在运行: python ur10e_DDPG_1_3.py")
    else:
        print("❌ 修复失败")