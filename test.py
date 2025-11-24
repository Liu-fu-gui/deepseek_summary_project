# 显卡测试是否可用
import torch
import platform
import psutil
import sys


def check_gpu_and_cpu_details():
    print("=== Python / PyTorch 基本信息 ===")
    print(f"Python 版本: {platform.python_version()}")
    print(f"PyTorch 版本: {torch.__version__}")
    print(f"CUDA 编译版本: {torch.version.cuda}")
    print(f"设备类型: {'GPU' if torch.cuda.is_available() else 'CPU'}")

    # 设备类型及大小信息汇总
    device_info = []
    if torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        device_info.append(f"GPU 数量: {gpu_count}")
        print(f"可用 GPU 数量: {gpu_count}")

        for i in range(gpu_count):
            print(f"\n=== GPU {i} 信息 ===")
            try:
                gpu_name = torch.cuda.get_device_name(i)
                capability = torch.cuda.get_device_capability(i)
                props = torch.cuda.get_device_properties(i)
                total_memory = props.total_memory / (1024 ** 3)
                device_info.append(f"GPU {i}: {gpu_name} ({total_memory:.2f} GB)")

                print(f"设备类型: GPU")
                print(f"GPU 名称: {gpu_name}")
                print(f"CUDA 版本: {torch.version.cuda}")
                print(f"计算能力: {capability[0]}.{capability[1]}")
                print(f"总显存: {total_memory:.2f} GB")
                print(f"已分配显存: {torch.cuda.memory_allocated(i)/1024**2:.2f} MB")
                print(f"保留显存: {torch.cuda.memory_reserved(i)/1024**2:.2f} MB")
            except Exception as e:
                print(f"获取 GPU {i} 信息时出错: {e}")
    else:
        device_info.append("未检测到 GPU 设备")
        print("\n=== GPU 信息 ===")
        print(f"未检测到可用的 GPU 设备,可能是cpu-only版本的pytorch")

    # CPU 信息收集
    print("\n=== CPU 信息 ===")
    cpu_info = platform.processor() or "未知"
    physical_cores = psutil.cpu_count(logical=False)
    logical_cores = psutil.cpu_count(logical=True)
    mem = psutil.virtual_memory()
    total_memory = mem.total / (1024 ** 3)
    device_info.append(f"CPU: {cpu_info} ({total_memory:.2f} GB 内存)")

    print(f"设备类型: CPU")
    print(f"CPU 型号: {cpu_info}")
    print(f"物理核心数: {physical_cores}")
    print(f"逻辑核心数: {logical_cores}")
    print(f"总内存: {total_memory:.2f} GB")
    print(f"可用内存: {mem.available/1024**3:.2f} GB")

    cpu_freq = psutil.cpu_freq()
    if cpu_freq:
        print(f"当前频率: {cpu_freq.current:.2f} MHz")
        print(f"最大频率: {cpu_freq.max:.2f} MHz")
    else:
        print("无法获取 CPU 频率信息")

    print(f"CPU 使用率: {psutil.cpu_percent(interval=1):.1f}%")

    # 未检测到的设备汇总
    print("\n=== 设备汇总 ===")
    for info in device_info:
        print(f"- {info}")


if __name__ == "__main__":
    check_gpu_and_cpu_details()