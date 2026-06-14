# GoogleMediaPipe

这是一个面向 AI 眼镜 / AR 眼镜的眼动追踪工具研发仓库。

项目目标不是只做一个 demo，而是逐步建立一套可校准、可平滑、可端侧部署的 gaze tracking 系统，最终服务于近眼相机和智能眼镜场景。

项目的使命是把“用户在看哪里”变成真实设备上可长期运行的输入信号，给 AI 眼镜提供注视交互、目标识别和端侧感知能力。

## 当前路线

1. 用 MediaPipe Face Mesh + Iris 做基础眼部特征提取
2. 通过 5 点或 9 点校准建立注视映射
3. 引入滤波和平滑，提高注视稳定性
4. 逐步替换或增强为更强的 gaze estimation 模型
5. 评估端侧部署，面向眼镜硬件落地

## 目录约定

- `data/`：原始数据、处理后数据、校准数据
- `docs/`：设计说明、实验记录、评估报告
- `scripts/`：采集、校准、评估脚本
- `configs/`：运行参数和实验配置
- `models/`：下载的任务模型和导出的权重
- `src/`：正式实现代码
- `tests/`：测试代码

## 当前定位

当前代码还不是完整的商业 SDK，而是一个已经跑通核心链路的原型和核心算法底座。

要走向可售卖的框架，还需要继续补齐稳定 API、设备抽象、配置系统、模型管理、打包发布和产品化支持。

## 当前策略

现阶段优先按“商业化框架路线”推进：先把框架、接口、配置、设备适配和发布能力做稳定，再持续优化底层追踪效果。

这样做不冲突，算法能力可以后续继续增强，但商业可交付形态会先建立起来。

## 现在先做什么

第一阶段建议先完成三件事：

- 跑通 MediaPipe 原型
- 建立校准数据格式
- 形成最小可运行闭环

对应的详细计划在 [AI_Glasses_Gaze_Tracking_Plan.md](AI_Glasses_Gaze_Tracking_Plan.md) 中。

## 快速启动

如果你现在没有真实摄像头或真实数据，先用离线烟雾测试验证整条链路：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/demo_smoke_test.py
```

这会生成：

- `data/demo/calibration_samples.jsonl`
- `data/demo/calibration_samples.manifest.json`
- `data/demo/linear_mapper.json`
- `docs/reports/demo_smoke_report.md`

如果你有摄像头并想看实时预览，再运行：

```bash
.venv/bin/python scripts/capture/mediapipe_preview.py
```
