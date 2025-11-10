#!/usr/bin/env python3
"""
修复UR10e执行器的控制范围
"""

def fix_actuator_ranges():
    """修复执行器控制范围以匹配UR10e规格"""
    xml_path = "./universal_robots_ur10e/ur10etest1_3.xml"

    print("🔧 修复UR10e执行器控制范围...")

    with open(xml_path, 'r') as f:
        content = f.read()

    # 修复控制范围以匹配UR10e的更大力矩
    updates = [
        ('ctrlrange="-150 150"', 'ctrlrange="-330 330"'),  # 大关节
        ('ctrlrange="-28 28"', 'ctrlrange="-56 56"'),      # 小关节
    ]

    for old_range, new_range in updates:
        if old_range in content:
            content = content.replace(old_range, new_range)
            print(f"✅ 更新: {old_range} → {new_range}")
        else:
            print(f"⚠️  未找到: {old_range}")

    # 写回文件
    with open(xml_path, 'w') as f:
        f.write(content)

    print("✅ 执行器控制范围已修复")

    # 验证修复结果
    with open(xml_path, 'r') as f:
        content = f.read()

    print("\n🔍 验证修复结果:")
    if 'ctrlrange="-330 330"' in content:
        print("✅ 大关节控制范围: ±330")
    if 'ctrlrange="-56 56"' in content:
        print("✅ 小关节控制范围: ±56")

if __name__ == "__main__":
    fix_actuator_ranges()