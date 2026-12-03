# IGEV++ 双目实时视差/点云界面

在实时窗口的左图依次点击两个端点即可测量毫米长度。第一下点击会冻结画面，空格恢复实时。在窗口里填写物体名称、尺子或卡尺量得的真值和允差，点击「应用真值」即可在结果表记录绝对误差和重复性，见 [测量精度验证说明](README_测量精度验证.md)。

## 算法选择

本项目选择 IGEV++ 作为深度学习立体匹配算法：

| 项目 | 结果 |
|---|---|
| KITTI Stereo 2015 当前排名 | 第 39 名 |
| D1-all | 1.51% |
| 代码 | [IGEV++ GitHub](https://github.com/gangweiX/IGEV-plusplus) |
| 许可证 | MIT |
| 榜单记录运行时间 | RTX 3090 上约 0.28 s/张 |

KITTI 榜单中还有排名更靠前的算法，但部分方法没有公开代码或依赖环境更复杂。IGEV++ 有公开推理代码、预训练权重和独立 demo，适合接入现有工程。这里仅使用预训练模型推理，不训练。

## 环境和权重

本项目使用的环境是：

```text
G:\DeepLearning\py310
```

已准备好的目录：

```text
igev-plusplus/
igev-plusplus/pretrained_models/igev_plusplus/kitti2015.pth
```

如果需要重新安装依赖：

```powershell
G:\DeepLearning\py310\python.exe -m pip install -r requirements_deep.txt
```

`timm` 必须使用 `0.5.4`，因为 IGEV++ 官方代码依赖该版本的 MobileNetV2 模块接口。

## 生成离线视差图

先执行步骤 4，得到已经极线校正的 `left_dis/right_dis`，然后执行：

```powershell
G:\DeepLearning\py310\python.exe step5_igev_disparity.py `
  --repo-dir igev-plusplus `
  --checkpoint igev-plusplus/pretrained_models/igev_plusplus/kitti2015.pth `
  --out-dir disparities_igev
```

输出：

```text
disparities_igev/000_disp.npy        # float32，实际视差像素值
disparities_igev/000_mask.npy        # 有效视差掩码
disparities_igev/000_disp_color.png  # 伪彩色视差图
```

生成对应点云：

```powershell
G:\DeepLearning\py310\python.exe step6_PointCloud.py `
  --disp-dir disparities_igev `
  --left-dir left_dis `
  --out-ply-dir ply_output_igev
```

## 实时界面

当前摄像头使用原有的左右拼接格式：一台摄像头输出 1280×480 图像，左半边是左相机，右半边是右相机。运行：

```powershell
G:\DeepLearning\py310\python.exe realtime_stereo_viewer.py `
  --camera-index 2 `
  --repo-dir igev-plusplus `
  --checkpoint igev-plusplus/pretrained_models/igev_plusplus/kitti2015.pth `
  --calib-file stereo_calibration.xml
```

默认右侧显示斜视点云。按 `D` 可切换到视差图，也可用 `--view-mode disparity` 直接打开视差模式。

界面布局：

```text
┌────────────────────────┬────────────────────────┐
│ 左侧：校正后的相机画面 │ 右侧：视差图或实时点云  │
│                        │ FPS / 推理时间 / 深度   │
└────────────────────────┴────────────────────────┘
```

操作：

- `Q` 或 `Esc`：退出
- `D`：右侧显示视差图
- `C`：右侧显示实时斜视点云
- `R`：点云模式下切换正视和斜视。正视与左侧画面同角度，斜视可看深度和遮挡变化。
- 左键：在校正左图选 A、B。第一点会冻结当前帧，第二点显示三维长度。`X` 清除选点，空格恢复实时。
- `V`：在视差图和点云之间切换
- `S`：保存左右校正图、`.npy` 视差、伪彩色视差和 PLY 点云
- `P`：只保存当前 PLY 点云

输出保存到 `realtime_outputs/`。窗口会持续读取摄像头的最新帧，不会因为模型推理较慢而积压旧帧。

实时点云使用 `Q` 矩阵把视差反投影到三维。斜视可看出场景深度和遮挡关系，正视的角度和颜色与校正左图对应。同一个像素有多个点时显示近处点，标准 640×480 单目画面默认保留全部有效点。按 `P` 或 `S` 保存完整的有效点云，可用 CloudCompare、MeshLab 或 Open3D 继续旋转查看。

如果显卡速度不够，可以降低输入尺寸和迭代次数：

```powershell
G:\DeepLearning\py310\python.exe realtime_stereo_viewer.py `
  --scale 0.5 `
  --valid-iters 8 `
  --camera-index 2 `
  --repo-dir igev-plusplus `
  --checkpoint igev-plusplus/pretrained_models/igev_plusplus/kitti2015.pth
```

注意：实时推理输入仍然必须是经过 `stereo_calibration.xml` 校正参数处理后的左右图像；如果摄像头不是左右拼接输出，需要另行改成双 VideoCapture 输入模式。
