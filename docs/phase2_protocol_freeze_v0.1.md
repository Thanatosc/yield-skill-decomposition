# Phase 2 实验协议冻结 v0.1

状态：`FROZEN BEFORE PHASE 2 DATA ACQUISITION AND FORMAL RESULT COMPUTATION`  
冻结日期：2026-08-12

## 1. 确认性范围

首轮 Phase 2 固定为 Iowa 与 Illinois、玉米与大豆、县级 2000–2024。选择这一范围的理由是：它在 Phase 1 Iowa 玉米之外同时增加州和作物两个外部有效性维度，又能在现有单机环境中完成联合时空阻断。更广的玉米带州集只作为确认性结果之后的扩展，不参与首轮结果选择。

确认性模型池为 Ridge、Random Forest、Extra Trees、Histogram Gradient Boosting 和 XGBoost。五个模型使用同一张县年特征表。LSTM 暂不进入确认性主比较，因为日序列输入会改变信息表征，容易把模型差异与输入差异混在一起。

## 2. 正式天气表征

Phase 2 主天气输入为 Daymet V4 R1 1 km 网格与 2024 Census 县界的精确相交面积加权结果。每个 Daymet 网格中心对应一个 1,000 m × 1,000 m 单元；县界先投影到 Daymet Lambert Conformal Conic 坐标系，再计算网格单元与县多边形的相交面积并归一化。

固定聚合顺序为：

1. 将每个变量的日尺度网格值按县域交叠面积聚合为县日值；
2. 用县日 `tmax`、`tmin` 构造 GDD 和极端高温日；
3. 再聚合为冻结的四个生长季窗口特征。

这一顺序避免把先在网格层构造的非线性温度指标直接平均后冒充县均指标。任一正权重网格在所需日期缺失即失败关闭，不做时空插补。县域有效网格覆盖率低于 99.5% 时不得进入正式实验。

主特征保留 `prcp`、`srad`、`tmax`、`tmin`、`vp`。`dayl` 是由地点与日期决定的量，`swe` 不在冻结的第 91–304 日窗口内承担核心农艺解释，因此不进入主特征集。五点均值只保留为 Phase 1 敏感性证据。作物面积加权天气可在 USDA Cropland Data Layer 管道稳定后作为敏感性分析，不能替换当前已冻结的面积加权主分析。

## 3. 信息集与比较

S0、S1、S1b、S2、S3 延续 `protocol_freeze_v0.2.md`。主 S3 的空间块为各州版本化农业统计区：Iowa 使用 Crop Reporting District，Illinois 使用 Agricultural Statistics District。另做“整州留出 × 留年”的跨州迁移敏感性，但它不进入 S0→S1→S2→S3 的序贯差值。

主比较均在共同 OOF 行和原始单产尺度进行：

- `MSE_S1 - MSE_S0_matched`
- `MSE_S2 - MSE_S1`
- `MSE_S3 - MSE_S2_matched`
- `1 - MSE_model,S3 / MSE_climatology,S3`

差值允许为负，仅称为预注册顺序下的序贯对比，不称为唯一、独立或因果成分。R² 只作描述。所有去趋势、标准化、调参、灾年阈值及基线均只使用对应外层训练数据。

## 4. 缺失与灾年分析

不把 USDA 县年缺失视为 MCAR，也不插补目标。主分析使用观测目标行，并同时报告完整县、平衡前缀（若存在）以及县级最少 15/20 个观测的敏感性。若方向冲突，标记为 `missingness_sensitive`。

灾年和丰年不能使用全样本目标事后定义。每个外层折只用训练数据的去趋势单产异常分布估计第 10/90 百分位，并据此标记测试年；按年分层结果为描述性结果，必须同时给出样本量和区间。

## 5. 正式运行硬门

正式 Phase 2 运行前必须具备：

- 可校验的 2024 Census 县界及 SHA-256；
- Iowa、Illinois 农业统计区映射；
- 四个“州 × 作物”的 USDA 原始响应和独立审计；
- 县—Daymet 网格面积权重清单及校验和；
- 完整面积加权县年天气特征表；
- 冻结配置、全量单元测试和小型烟雾测试全部通过；
- 显式 `--confirm-formal-run`，防止准备阶段误启动正式实验。

Daymet V4 R1 全北美年度变量文件很大，整文件下载被禁止。数据访问必须使用官方 OPeNDAP 或等价的可寻址分块方式，只读取 Iowa/Illinois 时间—空间窗口。认证信息只允许来自本地环境变量，不能进入配置、日志、结果或聊天记录。

## 6. 本阶段停止点

本阶段只完成协议、数据管道、模型与运行前审计。`scripts/preflight_phase2.py` 给出 `READY_FOR_FORMAL_PHASE2` 后停止，不启动完整 Phase 2 模型矩阵。
