#!/usr/bin/env python3
"""
快速修复UR10e网格文件中的材质引用问题
"""

import os

def fix_material_refs():
    """移除UR10e网格文件中的材质引用"""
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

    # 验证修复结果
    test_file = "./universal_robots_ur10e/assets/upperarm_0.obj"
    with open(test_file, 'r') as f:
        first_5_lines = [line.strip() for line in f.readlines()[:5]]

    print("\n🔍 修复后的文件预览:")
    for i, line in enumerate(first_5_lines):
        print(f"  {i+1}: {line}")

    print("\n✅ 材质引用已移除，现在MuJoCo应该能正确加载UR10e网格")

if __name__ == "__main__":
    fix_material_refs()