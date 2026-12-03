# 深度学习双目立体匹配

本目录在原有 SGBM 流程之外增加了 `step5_deep_raftstereo.py`。它使用预训练 RAFT-Stereo，对 `step4_rectify.py` 生成的校正图进行推理，输出格式与点云步骤兼容。

## 1. 准备依赖

在 `binocular` 目录执行（本项目已验证 `G:\DeepLearning\py310` 环境）：

```powershell
G:\DeepLearning\py310\python.exe -m pip install -r requirements_deep.txt
```

PyTorch 的 CUDA 版本请根据本机显卡和 CUDA 环境，从 PyTorch 官网选择安装命令；没有 NVIDIA GPU 时安装 CPU 版本也可以运行，只是速度较慢。

## 2. 准备 RAFT-Stereo 代码和权重

在当前目录克隆官方仓库：

```powershell
git clone https://github.com/princeton-vl/RAFT-Stereo.git raft-stereo
```

再按照官方仓库 README 的 `Pretrained models` 部分下载权重，并放到例如：

```text
binocular/raft-stereo/models/raftstereo-middlebury.pth
```

Middlebury 权重通常更适合非数据集场景的图片；如果使用其他权重，必须让脚本的网络配置与该权重的训练配置一致。

## 3. 运行深度学习立体匹配

先完成原有步骤 1～4，并确认：

```text
left_dis/left_000.jpg
right_dis/right_000.jpg
```

是同一时刻、已经极线校正后的左右图像。然后执行：

```powershell
G:\DeepLearning\py310\python.exe step5_deep_raftstereo.py `
    --raft-repo raft-stereo `
    --checkpoint raft-stereo/models/raftstereo-middlebury.pth `
    --out-dir disparities_dl
```

脚本会生成：

```text
disparities_dl/000_disp.npy        # float32，实际视差值，单位为像素
disparities_dl/000_mask.npy        # uint8，有效像素为 1
disparities_dl/000_disp_color.png  # 仅用于观察的伪彩色图
```

CPU 运行或显存不足时，可以降低输入尺寸和迭代次数。脚本仍会把结果恢复到原图大小，并把视差恢复到原图像素单位：

```powershell
G:\DeepLearning\py310\python.exe step5_deep_raftstereo.py `
    --raft-repo raft-stereo `
    --checkpoint raft-stereo/models/raftstereo-middlebury.pth `
    --scale 0.5 `
    --valid-iters 12
```

## 4. 生成深度学习结果对应的彩色点云

`step6_PointCloud.py` 现在支持指定视差目录和点云输出目录：

```powershell
G:\DeepLearning\py310\python.exe step6_PointCloud.py `
    --disp-dir disparities_dl `
    --left-dir left_dis `
    --out-ply-dir ply_output_dl
```

这样不会覆盖原来 SGBM 的 `disparities/` 和 `ply_output/`。

## 5. 重要说明

- 深度学习脚本输入的是**已极线校正**图像，不能直接使用未校正的原始左右图。
- RAFT-Stereo 输出的是右图匹配位置减左图位置，本项目已转换为点云需要的正视差 `x_left - x_right`。
- 深度学习模型的 `.npy` 是实际浮点视差，不是 SGBM 脚本中“视差乘以 16 后保存”的 `int16` 格式；现有 `step6_PointCloud.py` 已兼容两种格式。
- 视差图只是深度估计结果，生成点云仍然使用 `stereo_calibration.xml` 中的 `Q` 矩阵；若标定参数、图像尺寸或左右图编号不对应，点云尺度和形状都会错误。
