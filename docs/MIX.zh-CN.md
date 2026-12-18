# 人声为什么浮在伴奏前面？

[English](MIX.md) · [工作流](../WORKFLOW.zh-CN.md)

有时只是几个字过响，有时是伴奏让位过多，也可能是编曲故意留白。选稀疏主歌、密集副歌和一次裸露的衔接，分别验证。

1. **单听、撤轨、恢复。** 标清主唱、叠唱和效果返回。听完整句和下一次起音。`inspect_mix_session` 用 100 毫秒立体声窗，每 50 毫秒取一次。`review_at` 指主唱相对伴奏最弱的重叠窗，`dominant_at` 指接近第 90 百分位的重叠窗。重叠很少时先查留白，完全不重叠的频带会省略。
2. **只调一个推子。** 先单独调整主唱总线的 `fx.trim`。侧链取的是音量线之后、总线处理之前的信号。直接改 `rides` 可能同时改变伴奏的退让幅度，导致难以归因。
3. **测量合起来的伴奏。** 在已有混音上调用 `inspect_keyed_balance`。`key` 给主唱轨号，`exclude` 列其他人声，最长 12 秒。程序先用前文预热检测器，固定压缩、推子和静态均衡，只在内存旁通由主唱触发的动态均衡，在母带前比较伴奏总和。正值代表衰减，相位相消可能造成负值。
4. **等响复听。** 对整段混音匹配响度，保留内部比例。随机穿插 AA 或 BB。分别记录能否分辨、歌词是否清楚、偏好哪版。再听音箱、单声道和小音量。分频窗不能当成 LUFS 读数。这种偏好比较没有经过实验室双盲验证。

### 合成复现

`.venv/bin/python -m unittest discover -s scripts -p 'check_workflow.py'`

两个同相同幅的 2 kHz 声部各减 2 dB，相加后的衰减仍为 2 dB。测试还验证触发停止后的恢复。另一项把目标幅度从伴奏的一半切换到两倍，核对最弱和突出两个位置。真实录音中的混响、咬字和其他声部仍需复听。

### 研究与实现

- [主唱处理经验](https://www.soundonsound.com/techniques/vocal-processing)和[分组遮蔽研究](https://arxiv.org/abs/1803.09960)用于区分音量与频率遮蔽。
- [ITU BS.1770](https://www.itu.int/rec/R-REC-BS.1770-5-202311-I/en) 和 [EBU Tech 3341](https://tech.ebu.ch/docs/tech/tech3341.pdf) 提供响度测量背景。导出使用 FFmpeg ebur128，分频检查见 [mix_audit.py](../scripts/mix_audit.py)。
- 对比 [ReaMCP](https://github.com/danielkinahan/ReaMCP) 和 [REAPER DAW MCP](https://github.com/shvaykovski/reaper-daw-mcp-server) 的宿主操作。个人编曲师通常把修改写到独立源谱或工程，当前标签页接口用于检查和定位。
