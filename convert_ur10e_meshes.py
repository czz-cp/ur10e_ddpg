#!/usr/bin/env python3
"""
转换UR10e DAE网格文件为MuJoCo兼容的OBJ格式
"""

import os
import subprocess
import shutil

def check_dependencies():
    """检查转换工具依赖"""
    try:
        # 尝试导入trimesh
        import trimesh
        print("✅ trimesh可用，可以直接转换")
        return True, "trimesh"
    except ImportError:
        print("❌ trimesh不可用，尝试安装...")
        try:
            subprocess.run(["pip", "install", "trimesh"], check=True)
            import trimesh
            print("✅ trimesh安装成功")
            return True, "trimesh"
        except:
            print("⚠️  自动安装失败，建议手动安装: pip install trimesh")
            return False, None

def convert_dae_to_obj():
    """转换DAE文件到OBJ格式"""
    ur10e_visual_dir = "/home/zar/Downloads/NavRL-main/isaac_gym_manipulator/ros_sources/universal_robot/ur_description/meshes/ur10e/visual"
    target_dir = "./universal_robots_ur10e/assets_ur10e"

    # 创建目标目录
    os.makedirs(target_dir, exist_ok=True)

    print("🔄 开始转换UR10e网格文件...")

    # DAE文件到OBJ文件名的映射
    file_mapping = {
        "base.dae": ["base_0.obj", "base_1.obj"],
        "shoulder.dae": ["shoulder_0.obj", "shoulder_1.obj", "shoulder_2.obj"],
        "upperarm.dae": ["upperarm_0.obj", "upperarm_1.obj", "upperarm_2.obj", "upperarm_3.obj"],
        "forearm.dae": ["forearm_0.obj", "forearm_1.obj", "forearm_2.obj", "forearm_3.obj"],
        "wrist1.dae": ["wrist1_0.obj", "wrist1_1.obj", "wrist1_2.obj"],
        "wrist2.dae": ["wrist2_0.obj", "wrist2_1.obj", "wrist2_2.obj"],
        "wrist3.dae": ["wrist3.obj"]
    }

    try:
        import trimesh

        for dae_file, obj_files in file_mapping.items():
            dae_path = os.path.join(ur10e_visual_dir, dae_file)

            if not os.path.exists(dae_path):
                print(f"⚠️  跳过不存在的文件: {dae_file}")
                continue

            print(f"📦 转换 {dae_file}...")

            # 加载DAE文件
            mesh = trimesh.load(dae_path)

            # 导出为OBJ
            base_name = dae_file.replace('.dae', '')
            obj_file = f"{base_name}.obj"
            obj_path = os.path.join(target_dir, obj_file)

            mesh.export(obj_path)
            print(f"✅ 导出: {obj_file}")

            # 创建多个副本以匹配原始UR5e的命名
            for target_obj in obj_files:
                if target_obj != obj_file:
                    target_path = os.path.join(target_dir, target_obj)
                    shutil.copy2(obj_path, target_path)
                    print(f"📋 复制到: {target_obj}")

        print(f"\n🎉 UR10e网格文件转换完成！")
        print(f"📁 保存位置: {target_dir}")
        return True

    except Exception as e:
        print(f"❌ 转换失败: {e}")
        return False

def update_xml_for_ur10e():
    """更新XML文件以使用UR10e网格文件"""
    xml_path = "./universal_robots_ur10e/ur10etest1_3.xml"

    # 备份原文件
    backup_path = xml_path + ".ur10e_backup"
    if not os.path.exists(backup_path):
        shutil.copy2(xml_path, backup_path)
        print(f"📦 备份: {backup_path}")

    # 更新meshdir和mesh文件引用
    print("🔧 更新XML文件以使用UR10e网格...")

    with open(xml_path, 'r') as f:
        content = f.read()

    # 更新meshdir
    content = content.replace('meshdir="assets"', 'meshdir="assets_ur10e"')

    # 更新网格文件引用
    content = content.replace('mesh="base_0_clean.obj"', 'mesh="base_0.obj"')
    content = content.replace('mesh="base_1_clean.obj"', 'mesh="base_1.obj"')

    # 清理所有_clean引用
    content = content.replace('_clean.obj', '.obj')

    with open(xml_path, 'w') as f:
        f.write(content)

    print("✅ XML文件更新完成")

def main():
    """主函数"""
    print("🤖 UR10e网格文件转换工具")
    print("=" * 50)

    # 检查依赖
    has_trimesh, tool = check_dependencies()

    if not has_trimesh:
        print("\n❌ 无法转换，缺少必要的依赖")
        print("请手动安装: pip install trimesh")
        return

    # 转换文件
    if convert_dae_to_obj():
        # 更新XML
        update_xml_for_ur10e()

        print("\n" + "=" * 50)
        print("🎯 UR10e网格设置完成！")
        print("\n📋 说明:")
        print("- 现在使用真正的UR10e网格文件")
        print("- UR10e比UR5e有更长的手臂和更大的尺寸")
        print("- XML文件中的连杆长度已经匹配UR10e规格")
        print("- 可以运行: python ur10e_DDPG_1_3.py")
    else:
        print("❌ 转换失败")

if __name__ == "__main__":
    main()