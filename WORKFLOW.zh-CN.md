# 制作工作流

每次集中解决一个能听到的问题。把源谱、试听和实印混音分开。[English](WORKFLOW.md)

## 1 确认输入

用 `versions` 找到工程。从零重编只保留约定的人声与时间基准，分支只带入指定声部，局部修订保护旋律、歌词位置、留白和其他声部。禁止擅自沿用参考伴奏。

给 `new_project` 固定速度、拍号和 `parts`。音符行是 [小节, 拍, 时值拍数, MIDI 音高, 力度]，小节和拍从 1 起。`audio` 输入会原样保留录音及其中的伴奏。需要纯人声时先分离并单听，核对辅音、弱起、呼吸和末句。发布审核前逐轨声明来源。

## 2 挑选音色

确定这段缺的是节奏、和声、回应还是空间，再决定音区、起音、尾音和留白。先让已有乐器尝试。要换音色时用 `find_scene_sounds` 搜工作区 samples，或用 `find_splice_sounds` 检索 `~/Splice/sounds`。自定义目录用绝对路径 `ARRANGER_SPLICE`。按时长和首秒频谱重心排序，最多读取 120 个匹配文件。出现 `truncated` 就缩小关键词。文件名只能初筛明显循环，不能证明调性、许可或适用性。

```sh
.venv/bin/python scripts/client.py find_splice_sounds '{"query":"拨弦","seconds":0.8,"brightness":"dark"}'
```

在 Splice Desktop 预听，确认根音和许可。选择单声道或立体声 WAV，0.04–12 秒，8–96 kHz。下面的 `version` 用未混音草稿标识，另两项用命中结果替换。此处起点和时长用秒，移调范围为根音上下一个八度。

```json
{"version":"<草稿标识>","layers":[{"tone":"sample","sample":"<sample>","expected_sha256":"<sha256>","root":60,"db":-28,"notes":[[0.5,0.4,60,80],[1.25,0.5,63,65]]}],"moves":[]}
```

交给 `write_timbre_scene` 写入独立草稿，轮流单听、合奏和撤轨。没有改善就不采用。不自动购买、扣点或提交采样和凭证。[同步说明](https://support.splice.com/en/articles/8652631-where-do-splice-sounds-download-to) · [授权说明](https://support.splice.com/en/articles/8652642-splice-sounds-licensing-faq)

## 3 演奏与配器

先确认脉搏和低音，再写和声、回应和留白。主题回归至少改变一个有意义的部分，如句尾、音区或承担的角色。`edit_passage` 前先看 `score_view`。感觉断续时检查实际发声点，听到下一小节第一拍。保留有意的停顿。每段选一个主要声部，撤下它听一遍。

吉他按重拨、击勾弦、换弦和收音分类，先听干声慢句再加失真。钢琴跨换和弦听踏板，管乐按一口气检查时值，弦乐不能只凭慢起音就判断拍点准确。先做[混音对照](docs/MIX.zh-CN.md)，避免为了修音量问题而改谱。

## 4 混音与交付

1. 比较同一句的合奏、独奏、撤轨。保留原混、最简单改动和组合方案，用完整混音匹配响度。核对人声距离、伴奏总和的动态均衡损失以及单声道表现。
2. `export_reaper` 另存新版本。`write_mix_session` 接受完整混音方案及 `inspect_mix_session` 提供的 snapshot。从底轨重算，分别渲染实印版与制作版。检查 MIDI、引用、编码成品和真峰值。重新打开工程检查离线素材，实播问题段，游标归零。
3. 混音工程先只传 `version` 到 `delivery_check` 获取 `revision`。每条 `rounds` 填 `revision, stage, start, end, pass, heard`。基础五轮是 `timing, arrangement, balance, full_playback, host`。`issues` 逐条填 `revision, start, end, problem, change, recheck, resolved`。用秒记录。全曲从零听到结束。改动后审核失效，问题没解决就继续返工或明确报告阻塞。
4. `source_policy=voice_only` 另做 `sources` 和去掉全部人声返回的整首 `instrumental`。乐谱轨标 `new_score`，音频轨按来源填 `isolated_vocal, vocal_fx, local_clap, cc0_percussion, generated_noise` 或带 `source_note` 的 `original_recording, licensed_sample`。明确允许沿用伴奏时才能填 `authorized_backing` 并注明范围。哈希和标签不能替代溯源。重复提示要回到音乐判断。

### 节奏复核

动笔前独立听原录音，标出弱起、进鼓、唱句和收尾。分开标底鼓和军鼓。导出后用 `inspect_reference_sync` 对照实印分轨。把示例换成实际轨号和秒数，覆盖换段前后。变速或换鼓型时分窗检查。

```json
{"version":"<version>","timing":{"trim":0.1,"drums":[{"kind":"kick","track":2,"start":0,"end":8,"beat":0.5,"anchors":[0.1,2.1,4.1,6.1]}],"phrases":[{"track":4,"start":4,"end":6,"minimum":0.065}]}}
```

- 轨号和窗口编号从 1 开始。`start/end` 用工程时间，`beat` 为原录音每拍秒数。`anchors` 是原录音裁头前的独立标记，`trim` 为裁去的秒数。不要用新谱生成参考点。
- 也可在 `timing` 中加 `"drum_reference":"drums.wav"`，在鼓窗口用 `"exemplar":4.1` 取代 anchors，寻找同类鼓击。检查主唱可加 `"voice":{"track":1,"start":0,"end":30,"reference":"voice.wav"}`。参考文件放在项目库根目录，须为未裁头的 44.1 kHz 单声道或立体声 WAV，最长 10 分钟。只分析单独的鼓件和同一次演唱。分离素材用完即清理，不提交。
- 比较原位、提前及落后半拍的匹配数，容差 25 毫秒。人声以 3 秒为窗，正值表示延后。绝对偏移超过 20 毫秒或估计漂移超过 12 毫秒时复听。`skipped` 未测量。`phrases` 仅标本应持续的乐句，默认提示内部至少 65 毫秒的近静音。阈值只用于排查，混响可能掩盖断点。保留切分、换气和有意留白。
- 混音版用同一 `timing` 调 `delivery_check`，取当前 `revision` 和 `timing.timing_id`。在覆盖各窗口的 `stage=timing` 记录填 `timing_id`，逐一说明 `review` 编号，例如 `"decisions":{"1":"复听换段前后，重拍稳定，保留弱拍加花"}`。有问题就返工，重新核对。原创或缺少可测参照时才省略方案，在该轮填 `manual_reason` 和实际对照听感。手工复听不会显示为已测。用 Computer Use 在 REAPER 核实工程路径和输出，跨过切换点实播，最后停回开头。

## 5 复现

[示例](scripts/demo.py) 通过真实 stdio 客户端调用。`verify_portable.py` 在独立临时目录验证节奏示例。默认使用合成音频。需要外部录音或音高模型的测试会单独标注。通过测试不能证明音乐有吸引力或误差无法察觉。

## 6 开源边界

代码区和个人工作区分离。可提交源码、署名和可复现的合成测试。排除歌曲、工程、采样包、录音、凭证、私有笔记和个人路径。主观听感和测量结果分开写。参阅[贡献说明](CONTRIBUTING.md)。
