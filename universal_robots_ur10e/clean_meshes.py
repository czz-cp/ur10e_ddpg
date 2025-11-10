#!/usr/bin/env python3
"""
清理网格文件中的材质引用
"""

import os
import glob

def clean_mesh_files():
    """清理所有网格文件中的材质引用"""
    assets_dir = "./assets"

    # 获取所有obj文件
    obj_files = glob.glob(os.path.join(assets_dir, "*.obj"))

    print("🧹 清理网格文件中的材质引用...")

    for obj_file in obj_files:
        # 读取原文件
        with open(obj_file, 'r') as f:
            lines = f.readlines()

        # 过滤掉材质引用行
        cleaned_lines = []
        for line in lines:
            if not (line.startswith('mtllib ') or line.startswith('usemtl ')):
                cleaned_lines.append(line)

        # 写入清理后的文件
        clean_file = obj_file.replace('.obj', '_clean.obj')
        with open(clean_file, 'w') as f:
            f.writelines(cleaned_lines)

        print(f"✅ 清理完成: {os.path.basename(obj_file)}")

    print(f"\n🎯 清理了 {len(obj_files)} 个网格文件")

if __name__ == "__main__":
    clean_mesh_files()