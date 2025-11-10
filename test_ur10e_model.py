#!/usr/bin/env python3
"""
UR10e模型测试脚本
用于验证MuJoCo模型是否能正确加载和显示
"""

import os
import sys

def test_xml_syntax():
    """测试XML文件语法是否正确"""
    import xml.etree.ElementTree as ET

    files_to_test = [
        'universal_robots_ur10e/ur10etest1_3.xml',
        'universal_robots_ur10e/ur10etest1_3_simple.xml',
        'universal_robots_ur10e/scene.xml',
        'universal_robots_ur10e/scene_simple.xml'
    ]

    print("🔍 检查XML文件语法...")
    for file_path in files_to_test:
        try:
            tree = ET.parse(file_path)
            print(f"✅ {file_path}: XML语法正确")
        except ET.ParseError as e:
            print(f"❌ {file_path}: XML语法错误 - {e}")
        except FileNotFoundError:
            print(f"❌ {file_path}: 文件未找到")

def test_mujoco_loading():
    """测试MuJoCo模型加载"""
    try:
        import mujoco as mj
        print("\n🔍 测试MuJoCo模型加载...")

        # 测试简化版本
        try:
            model = mj.MjModel.from_xml_path('universal_robots_ur10e/ur10etest1_3_simple.xml')
            data = mj.MjData(model)
            print("✅ 简化UR10e模型加载成功")
            print(f"   - 关节数: {model.njnt}")
            print(f"   - 刚体数: {model.nbody}")
            print(f"   - 执行器数: {model.nu}")
        except Exception as e:
            print(f"❌ 简化UR10e模型加载失败: {e}")

        # 测试完整版本
        try:
            model = mj.MjModel.from_xml_path('universal_robots_ur10e/ur10etest1_3.xml')
            data = mj.MjData(model)
            print("✅ 完整UR10e模型加载成功")
        except Exception as e:
            print(f"⚠️  完整UR10e模型加载失败: {e}")

    except ImportError:
        print("\n❌ MuJoCo未安装，无法测试模型加载")
        print("   安装方法: pip install mujoco")

def check_mesh_files():
    """检查网格文件是否存在"""
    print("\n🔍 检查网格文件...")
    mesh_dir = 'universal_robots_ur10e/assets'

    if not os.path.exists(mesh_dir):
        print(f"❌ 网格文件目录不存在: {mesh_dir}")
        return

    required_meshes = [
        'base_0.obj', 'base_1.obj',
        'shoulder_0.obj', 'shoulder_1.obj', 'shoulder_2.obj',
        'upperarm_0.obj', 'upperarm_1.obj', 'upperarm_2.obj', 'upperarm_3.obj',
        'forearm_0.obj', 'forearm_1.obj', 'forearm_2.obj', 'forearm_3.obj',
        'wrist1_0.obj', 'wrist1_1.obj', 'wrist1_2.obj',
        'wrist2_0.obj', 'wrist2_1.obj', 'wrist2_2.obj',
        'wrist3.obj'
    ]

    missing_meshes = []
    for mesh in required_meshes:
        mesh_path = os.path.join(mesh_dir, mesh)
        if not os.path.exists(mesh_path):
            missing_meshes.append(mesh)

    if missing_meshes:
        print(f"❌ 缺失网格文件: {len(missing_meshes)}个")
        for mesh in missing_meshes:
            print(f"   - {mesh}")
    else:
        print(f"✅ 所有网格文件存在 ({len(required_meshes)}个)")

def main():
    """主测试函数"""
    print("🤖 UR10e模型测试工具")
    print("=" * 50)

    # 切换到正确的目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    # 运行测试
    test_xml_syntax()
    check_mesh_files()
    test_mujoco_loading()

    print("\n" + "=" * 50)
    print("✨ 测试完成!")
    print("\n💡 建议:")
    print("1. 如果简化模型能加载但完整模型不能，说明网格文件有问题")
    print("2. 使用scene_simple.xml进行初步测试")
    print("3. 如果机械臂显示残缺，尝试使用简化版本")

if __name__ == "__main__":
    main()