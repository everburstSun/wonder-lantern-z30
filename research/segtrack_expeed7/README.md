# 目标跟踪：EXPEED 7 版

NanoTrack + PicoSAM3 跟踪算法的 int8 定点版，给 EXPEED 7 的 Cortex-A53 用：AArch64，有 NEON，没有 SDOT 指令。EXPEED 6 版在 [../segtrack_expeed6](../segtrack_expeed6)，两个文件夹互不依赖。

**状态**：2026-12-30 在模拟器里测过，没有上真机。60 帧跟踪结果与 EXPEED 6 版逐字节相同，与桌面版的框平均 IoU 0.934。

| 单核 800 MHz，每帧 | 模型值 | 保守值 |
|---|---|---|
| 只用 NanoTrack（159×159） | 24 ms，42 fps | 37 ms，27 fps |
| 只用 NanoTrack（原版 255×255） | 约 56 ms，18 fps | 约 87 ms，11 fps |
| PicoSAM3 跑一次 | 140 ms | 约 220 ms |

## 这些时间有多可靠

- 时序模型没有用 EXPEED 7 校准过。用它算两个网络，再与 ncnn 在树莓派 3B+（同样是 Cortex-A53）上的公开实测比，得到的时间只有实测的 0.75 倍（ResNet-50）和 0.64 倍（MobileNet v1）。差距里也有推理引擎不同的因素，分不开；保守值按 0.64 倍折算。
- 固件里没有找到主频。800 MHz 参考的是同厂的 M20V（GoPro GP2），用 `--model mhz=1000` 可以换。
- 缓存大小、内存延迟和带宽也是假设值，一起取最坏时只慢约 5%。

CPU 的情况：4 个 Cortex-A53，3 个跑相机系统，1 个跑 Linux（来自 Z8 固件的设备树和 WonderLantern 的 `z63-qemu`）。芯片里还有 CEVA-XM6 视觉 DSP 和名为 `NP2K` 的单元，这里没有用到。

## 运行

需要带 lld 的 clang（用的是 Homebrew LLVM 18.1.8，位置可以用环境变量 `LLVM` 指定），Python 环境里要有 numpy、opencv、onnx、capstone、unicorn（用的是 2.1.4；作者用 conda 环境 `nikon`）。不需要 QEMU。

```sh
python research/segtrack_expeed7/bench.py          # 全部，约 2 分半钟
python research/segtrack_expeed7/bench.py nets track --model mhz=1000
```

`boards` 时序模型对比树莓派实测；`nets` 两个网络的精度和耗时；`track` 60 帧跟踪和一帧的耗时。结果写到 `build/segtrack_expeed7`。如果 EXPEED 6 版已经跑过，会顺便检查两边输出是否逐字节相同。

## 文件

| 文件 | 作用 |
|---|---|
| `engine64.c` `kernels64.S` `engine.h` | 推理引擎，要放进相机的部分 |
| `track.c` | 完整的一帧：裁剪、两个网络、后处理、修正框，要放进相机的部分 |
| `convert.py` `netfloat.py` | 把 ONNX 模型转成引擎用的 int8 程序 |
| `guest.h` `guest.ld` `nettest.c` | 模拟器里运行的测试程序 |
| `a53run.c` `decode64.py` | Unicorn 宿主程序和 Cortex-A53 时序模型（`a53run.c` 是 GPL-2.0-or-later，其余是 MIT） |
| `a53nets.py` | 生成与树莓派对比用的 MobileNet v1 和 ResNet-50 |
| `crops.py` `maketest.py` `cmptest.py` `trackcmp.py` `report.py` | 生成测试数据、比对、汇总 |

内存：`nano.bin` 0.4 MB，`pico.bin` 1.4 MB，工作内存 1.6 MB（两个网络共用），另外 `net_prepare()` 会把权重重排一份。重排缓冲默认 20 MB，那是给 ResNet-50 对比用的；只跑这两个网络时用 `-DPOOL="(2<<20)"` 编译就够，已验证。

`convert.py`、`netfloat.py`、`crops.py`、`maketest.py`、`cmptest.py`、`trackcmp.py`、`report.py`、`track.c`、`nettest.c`、`engine.h`、`guest.h`、`guest.ld` 在两个文件夹里内容相同，改一份时记得同步另一份。

## 放进相机之前还缺什么

- **选目标**：目标模板在转换时就写进了 `nano.bin` 的权重里，换一个目标要在电脑上重新转换。机内要能选目标，得补上模板这一支：对 127×127 的模板图跑一遍骨干网络，再把结果填进相关层的权重。
- **PicoSAM3 隔帧跑**：`track.c` 现在每帧都跑 PicoSAM3。要改成每 15 帧一次，得放到另一个核上，不然那一帧会卡住；`segtrack.py` 的修正只保留 5 帧，也要跟着改。
- **接画面**：输入是内存里的一帧 BGR 图，还没接相机的取景缓冲，也没算原厂固件占用的 CPU。
- 只测过单核，没有上过真机。

接口在 `engine.h`：每个网络先调用一次 `net_prepare()`，之后每帧调用 `net_run(net, 工作内存, 0)`。用法照 `track.c`。

## 为什么用 159×159

NanoTrack 训练时的搜索图是 255×255，缩到 159 不用重新训练，速度快 2.4 倍。在 OpenCV 的 david、dudek、faceocc2 三段序列上，与标注框的平均 IoU：

| 搜索图 | 逐帧跑 | 按 Z30 能达到的帧率跳帧跑 |
|---|---|---|
| 255 | 0.74 | 0.54 |
| **159** | **0.75** | **0.62** |
| 143 | 0.68 | 0.60 |
| 127 | 0.42 | 0.41 |

`bench.py --search 255` 可以跑回原版。

## 不在仓库里的东西

模型和桌面版算法在 `zhiyun-crane-m` 项目里，默认去本仓库旁边找，也可以用环境变量 `SEGTRACK` 指定。测试时用的文件（SHA-256）：

```
796910a927ce7ee18ecc9476b9fe4fb9d3a68a459ed91b89ce0e9c0959641d3c  tools/segtrack.py
530bdd0cd00f19afab79a863e71ba71e3312395a5dc9151af675082bdaaa2fc4  models/nanotrack_backbone_sim.onnx
0d8c0637be849f092cc7236cae02e55c8b9455ebe37ba50601d6115db4247cd9  models/nanotrack_head_sim.onnx
db063bce97a179fb376dff344e7d05651d15c913890aa25cc589a3adb7ec5462  models/PicoSAM3_SAM3_student_best.onnx
```

测试视频和图片在第一次运行时从 OpenCV 的仓库下载。
