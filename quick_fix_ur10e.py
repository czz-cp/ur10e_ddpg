#!/usr/bin/env python3
"""
快速修复UR10e网格路径问题
"""

import os
import shutil

def quick_fix():
    """快速修复网格文件路径"""
    print("🔧 快速修复UR10e网格路径问题...")

    # 将UR10e网格文件复制到原来的assets目录
    source_dir = "./universal_robots_ur10e/assets_ur10e"
    target_dir = "./universal_robots_ur10e/assets"

    print(f"📁 从 {source_dir} 复制到 {target_dir}")

    # 创建目标目录（如果不存在）
    os.makedirs(target_dir, exist_ok=True)

    # 复制所有UR10e网格文件
    ur10e_files = [f for f in os.listdir(source_dir) if f.endswith('.obj')]

    for file in ur10e_files:
        source_path = os.path.join(source_dir, file)
        target_path = os.path.join(target_dir, file)

        # 备份原文件
        if os.path.exists(target_path):
            backup_path = target_path + ".ur5e_backup"
            if not os.path.exists(backup_path):
                shutil.copy2(target_path, backup_path)
                print(f"📦 备份: {file} -> {file}.ur5e_backup")

        # 复制UR10e文件
        shutil.copy2(source_path, target_path)
        print(f"✅ 复制UR10e: {file}")

    # 修复XML文件中的meshdir路径
    xml_path = "./universal_robots_ur10e/ur10etest1_3.xml"
    with open(xml_path, 'r') as f:
        content = f.read()

    # 改回原来的assets目录
    content = content.replace('meshdir="./universal_robots_ur10e/assets_ur10e"', 'meshdir="assets"')

    with open(xml_path, 'w') as f:
        f.write(content)

    print("✅ XML文件路径已修复")

    print("\n🎯 修复完成！")
    print("现在运行: python ur10e_DDPG_1_3.py")
    print("应该能看到完整的UR10e机械臂")

if __name__ == "__main__":
    quick_fix()