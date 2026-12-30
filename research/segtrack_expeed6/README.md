# 目标跟踪：EXPEED 6（Z30）版

NanoTrack + PicoSAM3 跟踪算法的 int8 定点版，给 Z30 的 Cortex-A7 用：单核、400 MHz、没有 NEON 和浮点单元。EXPEED 7 版在 [../segtrack_expeed7](../segtrack_expeed7)，两个文件夹互不依赖。

**状态**：2026-12-30 在模拟器里测过，没有上真机。60 帧跟踪没有跟丢，与桌面版的框平均 IoU 0.934。

| 单核 400 MHz，每帧 | 时间 | 帧率 |
|---|---|---|
| 只用 NanoTrack（159×159） | 153 ms | 6.5 fps |
| 只用 NanoTrack（原版 255×255） | 372 ms | 2.7 fps |
| PicoSAM3 跑一次 | 1065 ms | |
| 两个网络每帧都跑（159×159） | 1218 ms | 0.82 fps |

时间来自按真机跑分校准的时序模型，多数项目误差在 5% 以内，最大 7.3%（内存拷贝）。

## 运行

需要编译好的 `z30-qemu`、`arm-none-eabi-gcc`（用的是 13.2.Rel1），Python 环境里要有 numpy、opencv、onnx、capstone 和 glib 头文件（作者用 conda 环境 `nikon`）。

```sh
python research/segtrack_expeed6/bench.py          # 全部，约 1 分钟
python research/segtrack_expeed6/bench.py nets track
```

`calib` 时序模型对比真机跑分；`nets` 两个网络的精度和耗时；`track` 60 帧跟踪和一帧的耗时；`float` 原样的 float32 模型有多慢。结果写到 `build/segtrack_expeed6`。

## 文件

| 文件 | 作用 |
|---|---|
| `engine.c` `kernels.S` `engine.h` | 推理引擎，要放进相机的部分 |
| `track.c` | 完整的一帧：裁剪、两个网络、后处理、修正框，要放进相机的部分 |
| `convert.py` `netfloat.py` | 把 ONNX 模型转成引擎用的 int8 程序 |
| `start.S` `guest.h` `guest.ld` `nettest.c` `floatref.c` `calib.c` | 模拟器里运行的测试程序 |
| `a7time.c` `decode.py` | QEMU 的 Cortex-A7 时序插件（GPL-2.0-or-later，其余是 MIT） |
| `crops.py` `maketest.py` `cmptest.py` `trackcmp.py` `report.py` `calib.py` | 生成测试数据、比对、汇总 |

内存：`nano.bin` 0.4 MB，`pico.bin` 1.4 MB，工作内存 1.6 MB（两个网络共用）。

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
