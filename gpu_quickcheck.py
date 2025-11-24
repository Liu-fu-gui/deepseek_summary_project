# -*- coding: utf-8 -*-
# 一键多参数 GPU 体检（只输出你关心的信息）
# 输出：真实卡名 / 架构 / 是否独享 / 同时人数估计 / 你的算力占比 / PCIe带宽 / 功率上限 / 频率 / 显存
import subprocess, time, statistics, re

def run(cmd):
    return subprocess.run(cmd, shell=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True).stdout.strip()

# ---------- 基础读取 ----------
def product_block():
    return run("nvidia-smi -q")

def get_field(text, key):
    m = re.search(rf"{re.escape(key)}\s*:\s*(.+)", text)
    return m.group(1).strip() if m else "未知"

def get_product_name(q):
    return get_field(q, "Product Name")

def get_arch(q):
    return get_field(q, "Product Architecture")

def is_vgpu():
    return "vGPU" in run("nvidia-smi -L")

def pcie_info(q):
    # 解析当前 PCIe 代际与宽度
    gen = "未知"; width = "未知"
    # 找到“PCIe Generation”块的 Current
    mg = re.search(r"PCIe Generation.*?\n\s*Max\s*:\s*(.+?)\n\s*Current\s*:\s*(.+?)\n", q, re.S)
    if mg: gen = mg.group(2).strip()
    # 找到“Link Width”块的 Current
    mw = re.search(r"Link Width.*?\n\s*Max\s*:\s*(.+?)\n\s*Current\s*:\s*(.+?)\n", q, re.S)
    if mw: width = mw.group(2).strip()
    return gen, width

def enforced_power_limit(q):
    v = get_field(q, "Enforced Power Limit")
    return v if v != "未知" else get_field(q, "Default Power Limit")

def mem_info():
    total = run("nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits")
    used  = run("nvidia-smi --query-gpu=memory.used  --format=csv,noheader,nounits")
    try:
        return f"{float(used):.0f} / {float(total):.0f} MiB"
    except:
        return f"{used} / {total}"

def sm_clock_now():
    clk = run("nvidia-smi --query-gpu=clocks.sm --format=csv,noheader,nounits")
    return f"{clk} MHz" if clk else "未知"

# ---------- 人数估计（空闲观察 5s） ----------
def estimate_people():
    vals = []
    for _ in range(5):  # 5 秒
        u = run("nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits")
        try: vals.append(float(u))
        except: vals.append(0.0)
        time.sleep(1)
    avg = statistics.mean(vals)
    if   avg < 5:   return "1人（只有你）", avg
    elif avg < 20:  return "2–3人", avg
    elif avg < 40:  return "3–4人", avg
    else:           return "4人以上", avg

# ---------- 5 秒算力测试（可选，有 CUDA 版 PyTorch 时自动运行） ----------
def quick_tflops_5s():
    try:
        import torch
    except Exception:
        return None, None
    if not torch.cuda.is_available():
        return None, None
    n = 12000
    a = torch.randn((n,n), device="cuda", dtype=torch.float16)
    b = torch.randn((n,n), device="cuda", dtype=torch.float16)
    torch.cuda.synchronize()
    t0, it = time.time(), 0
    while time.time() - t0 < 5:
        c = a @ b
        it += 1
    torch.cuda.synchronize()
    sec = time.time() - t0
    tflops = 2*(n**3)*it/sec/1e12
    # 以 L40S FP16 ≈ 181 TFLOPS 做百分比参考
    pct = tflops / 181.0 * 100.0
    return tflops, pct

# ---------- 汇总输出 ----------
q = product_block()
card_name = get_product_name(q)
arch      = get_arch(q)
gen, width = pcie_info(q)
pwr_lim   = enforced_power_limit(q)
mem       = mem_info()
clk       = sm_clock_now()
people_str, idle_avg = estimate_people()
tflops, pct = quick_tflops_5s()

print("=== GPU 使用情况（多参数简报）===")
print(f"真实卡名         : {card_name}")
print(f"架构             : {arch}")
print(f"是否独享         : {'否（vGPU/虚拟化）' if is_vgpu() else '可能是（未检测到 vGPU）'}")
print(f"当前同时使用人数 : {people_str}（空闲期平均利用率≈{idle_avg:.1f}%）")
if tflops is not None:
    print(f"你的实测算力     : {tflops:.1f} TFLOPS（≈ L40S 整卡 {pct:.1f}%）")
else:
    print("你的实测算力     : 未测试（需安装 CUDA 版 PyTorch）")
print(f"PCIe 带宽        : Gen {gen}  / Link {width}")
print(f"功率上限         : {pwr_lim}")
print(f"当前SM频率       : {clk}")
print(f"显存（用/总）    : {mem}")
print("================================")
