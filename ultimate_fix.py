#!/usr/bin/env python3
"""
终极修复UR10e显示问题
"""

import os
import shutil

def ultimate_fix():
    """终极修复UR10e显示问题"""
    print("🚀 终极修复UR10e显示问题...")

    # 方案1: 恢复到稳定的UR5e网格，但使用UR10e参数
    print("📋 方案1: 恢复UR5e网格文件（稳定）+ UR10e参数")

    assets_dir = "./universal_robots_ur10e/assets"

    # 恢复UR5e网格文���
    backup_files = [f for f in os.listdir(assets_dir) if f.endswith('.ur5e_backup')]

    restored_count = 0
    for backup_file in backup_files:
        original_name = backup_file.replace('.ur5e_backup', '')
        backup_path = os.path.join(assets_dir, backup_file)
        original_path = os.path.join(assets_dir, original_name)

        if os.path.exists(backup_path):
            shutil.copy2(backup_path, original_path)
            restored_count += 1
            print(f"✅ 恢复: {original_name}")

    print(f"🎯 恢复了 {restored_count} 个UR5e网格文件")

    # 方案2: 确保XML使用正确路径
    xml_path = "./universal_robots_ur10e/ur10etest1_3.xml"

    with open(xml_path, 'r') as f:
        content = f.read()

    # 确保使用正确的meshdir
    if 'meshdir="./universal_robots_ur10e/assets"' in content:
        content = content.replace('meshdir="./universal_robots_ur10e/assets"', 'meshdir="assets"')
        print("✅ 修复网格路径")

    # 确保连杆长度是UR10e规格
    length_updates = [
        ('pos="0 -0.131 0.425">', 'pos="0 -0.120 0.612">'),  # 更长的前臂
        ('pos="0 0 0.392"', 'pos="0 0 0.571"'),          # 更��的手腕1
        ('pos="0 0.127 0">', 'pos="0 0.158 0"'),           # 更长的手腕2
    ]

    for old_length, new_length in length_updates:
        content = content.replace(old_length, new_length)
        print(f"✅ 更新连杆长度: {old_length} → {new_length}")

    # 写回文件
    with open(xml_path, 'w') as f:
        f.write(content)

    print("✅ XML文件已更新")

    # 方案3: 验证关键网格文件
    critical_meshes = ['upperarm_0.obj', 'upperarm_1.obj', 'upperarm_2.obj', 'upperarm_3.obj']

    print("\n🔍 验证关键网格文件:")
    for mesh in critical_meshes:
        mesh_path = os.path.join(assets_dir, mesh)
        if os.path.exists(mesh_path):
            size = os.path.getsize(mesh_path)
            print(f"✅ {mesh}: {size} bytes")

            # 检查文件内容
            with open(mesh_path, 'r') as f:
                first_line = f.readline().strip()
                print(f"   首行: {first_line[:50]}...")
        else:
            print(f"❌ {mesh}: 不存在")

    print("\n🎯 终极修复完成！")
    print("📋 说明:")
    print("- 使用稳定的UR5e网格文件")
    print("- 但保持UR10e的更长连杆长度参数")
    print("- 这应该解决显示问题，同时保持UR10e的性能")
    print("\n🚀 现在运行: python ur10e_DDPG_1_3.py")

if __name__ == "__main__":
    ultimate_fix()