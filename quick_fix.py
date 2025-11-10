#!/usr/bin/env python3
"""
快速修复UR10e显示问题
"""

import os
import shutil

def quick_fix():
    """快速修复网格文件路径问题"""
    print("🔧 快速修复UR10e显示问题...")

    # 1. 将清理后的网格文件复制到assets目录
    source_dir = "./universal_robots_ur10e/assets"

    # 重命名清理后的文件，去掉_clean后缀
    clean_files = [f for f in os.listdir(source_dir) if f.endswith("_clean.obj")]

    print(f"📁 找到 {len(clean_files)} 个清理后的网格文件")

    for clean_file in clean_files:
        original_name = clean_file.replace("_clean.obj", ".obj")
        clean_path = os.path.join(source_dir, clean_file)
        original_path = os.path.join(source_dir, original_name)

        # 备份原文件
        if os.path.exists(original_path):
            backup_path = original_path + ".backup"
            shutil.copy2(original_path, backup_path)
            print(f"📦 备份: {original_name} -> {original_name}.backup")

        # 复制清理版本
        shutil.copy2(clean_path, original_path)
        print(f"✅ 修复: {original_name}")

    print("\n🎯 网格文件修复完成！")
    print("现在可以运行: python ur10e_DDPG_1_3.py")
    print("建议使用简化版本避免网格文件问题")

if __name__ == "__main__":
    quick_fix()