#!/usr/bin/env python3
"""
快速修复UR10e网格文件中的材质引用问题
"""

import os

def fix_material_references():
    """移除网格文件中的材质引用"""
    assets_dir = "./universal_robots_ur10e/assets"

    print("🔧 修复UR10e网格文件中的材质引用...")

    obj_files = [f for f in os.listdir(assets_dir) if f.endswith('.obj')]

    fixed_count = 0

    for obj_file in obj_files:
        file_path = os.path.join(assets_dir, obj_file)

        # 读取原文件
        with open(file_path, 'r') as f:
            lines = f.readlines()

        # 过滤掉材质相关的行
        cleaned_lines = []
        for line in lines:
            # 移除材质库引用和材质使用行
            if not (line.startswith('mtllib ') or line.startswith('usemtl ')):
                cleaned_lines.append(line)

        # 写回文件
        with open(file_path, 'w') as f:
            f.writelines(cleaned_lines)

        fixed_count += 1
        print(f"✅ 修复: {obj_file}")

    print(f"\n🎯 修复完成！处理了 {fixed_count} 个网格文件")
    print("现在可以运行: python ur10e_DDPG_1_3.py")

if __name__ == "__main__":
    fix_material_references()