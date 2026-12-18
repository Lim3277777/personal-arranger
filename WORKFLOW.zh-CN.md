# 制作工作流

每次集中解决一个能听到的问题。把源谱、试听和实印混音分开。[English](WORKFLOW.md)

## 1 确认输入

用 `versions` 找到工程。从零重编只保留约定的人声与时间基准，分支只带入指定声部，局部修订保护旋律、歌词位置、留白和其他声部。禁止擅自沿用参考伴奏。

给 `new_project` 固定速度、拍号和 `parts`。音符行是 [小节, 拍, 时值拍数, MIDI 音高, 力度]，小节和拍从 1 起。`audio` 输入会原样保留录音及其中的伴奏。需要纯人声时先分离并单听，核对辅音、弱起、呼吸和末句。发布审核前逐轨声明来源。

## 2 挑选音色

确定这段缺的是节奏、和声、回应还是空间，再决定音区、起音、尾音和留白。先让已有乐器尝试。要换音色时用 `find_scene_sounds` 搜工作区 samples，或用 `find_splice_sounds` 检索 `~/Splice/sounds`。自定义目录用绝对路径 `PHRASEWEAVE_SPLICE`。按时长和首秒频谱重心排序，最多读取 120 个匹配文件。出现 `truncated` 就缩小关键词。文件名只能初筛明显循环，不能证明调性、许可或适用性。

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
3. 混音工程先只传 `version` 到 `delivery_check` 获取 `revision`。每条 `rounds` 填 `revision, stage, start, end, pass, heard`。基础四轮是 `arrangement, balance, full_playback, host`。`issues` 逐条填 `revision, start, end, problem, change, recheck, resolved`。用秒记录。全曲从零听到结束。改动后审核失效，问题没解决就继续返工或明确报告阻塞。
4. `source_policy=voice_only` 另做 `sources` 和去掉全部人声返回的整首 `instrumental`。乐谱轨标 `new_score`，音频轨按来源填 `isolated_vocal, vocal_fx, local_clap, cc0_percussion, generated_noise` 或带 `source_note` 的 `original_recording, licensed_sample`。明确允许沿用伴奏时才能填 `authorized_backing` 并注明范围。哈希和标签不能替代溯源。重复提示要回到音乐判断。

## 5 复现

[示例](scripts/demo.py) 通过真实 stdio 客户端调用。`verify_portable.py` 在独立临时目录验证节奏示例。默认使用合成音频。需要外部录音或音高模型的测试会单独标注。通过测试不能证明音乐有吸引力或误差无法察觉。

## 6 开源边界

代码区和个人工作区分离。可提交源码、署名和可复现的合成测试。排除歌曲、工程、采样包、录音、凭证、私有笔记和个人路径。主观听感和测量结果分开写。参阅[贡献说明](CONTRIBUTING.md)。
