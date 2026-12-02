# 正式实验配置命名

一个 TOML 对应一个实验条件和一个训练 seed。保留 `pilot.toml` 作为短训练和闭环验证入口，保留 `baseline.toml` 作为公开 checkpoint 的评测入口。正式实验可从就近的配置复制。

```text
configs/<benchmark>/<model>__<task-scope>__s-<state>__a-<action>__seed-<NNN>.toml
```

| 片段 | 写法 |
|---|---|
| `<benchmark>` | 用目录名，例如 `libero` 或 `robotwin` |
| `<model>` | 写模型简称，例如 `pi05`。当前训练入口使用 π0.5 |
| `<task-scope>` | 用短横线分隔任务名，例如 `blocks-ranking-rgb-clean`。LIBERO 四个标准 suite 可用 `standard4`。实际任务由 TOML 的 `task` 和可选的 `task_ids` 决定 |
| `s-<state>` | `s-none` 对应 `state = "none"`，`s-q-g` 对应 `state = "q+g"`，`s-eef-g` 对应 `state = "eef+g"` |
| `a-<action>` | `a-native-eef` 对应 `action = "native_eef"`，`a-absolute-joint` 对应 `action = "absolute_joint"` |
| `seed-<NNN>` | 与 TOML 的 `seed` 一致，至少三位，例如 `seed-001` 对应 `seed = 1` |

```text
configs/libero/pi05__standard4__s-none__a-native-eef__seed-000.toml
configs/libero/pi05__standard4__s-eef-g__a-native-eef__seed-000.toml
configs/robotwin/pi05__blocks-ranking-rgb-clean__s-q-g__a-absolute-joint__seed-000.toml
```

前两个文件可组成一组 STATE 对照。同一个 seed 下只改变 `state`，固定数据版本和切分、初始 checkpoint、训练预算、预测窗口、执行步数和评测条件。文件名供人查阅，运行参数以 TOML 内容为准。
