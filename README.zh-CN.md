# 个人音乐室 · PhraseWeave

[English](README.md) · [Windows 与 macOS 安装](docs/SETUP.md) · [编曲流程](WORKFLOW.zh-CN.md) · [混音笔记](docs/MIX.zh-CN.md)

用 Astra 编曲，在 REAPER 里听和改。哪怕你不会弹琴，也可以从一句听感开始。

> 第一段唱得太靠前了。把人声往乐队里收一点，但别丢掉换气声。副歌先别动，做两版给我听。

你可以把这句话交给接好 PhraseWeave 的 Astra。让它先找出主唱和伴奏分别在哪几秒变响，再试着调整这几句。打开新工程，你能单独听主唱、关掉一件乐器，或者把调整过的那一句和原来那一句来回比较。

## 先听一个例子

准备好 Python 3.12。下载[项目压缩包](https://github.com/Lim3277777/PhraseWeave/archive/refs/heads/main.zip)，解压后打开项目文件夹。

- **Windows x64**　双击 [Windows.cmd](Windows.cmd)。需要安装 Python 的 py 启动器。
- **macOS**　在项目文件夹打开终端，运行下面三行。

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r scripts/mcp-reqs.txt
.venv/bin/python scripts/demo.py
```

首次运行需要联网安装依赖。示例是四小节电钢琴、贝斯和底鼓，用本地合成音色生成。直接播放输出目录里的 M4A，或者用 REAPER 打开同名 RPP 看分轨。你还会得到 MIDI、源谱和一份带静音 MIDI 参考轨的制作工程。

## 和 Astra 一起改

按[连接说明](docs/SETUP.md)把本地 MCP 服务接入你使用的客户端，再让 Astra 读取 [SKILL.md](SKILL.md)。示例可以独立运行。仓库不附带 Astra、REAPER 或商业音源。

可以先试这三个要求。

1. “打开 Night Ferry，前两小节让贝斯跟底鼓一起落下，后两小节留一点空拍。”
2. “保留音符，换一个暗一点的拨弦音色。先让我听它和贝斯放在一起的感觉。”
3. “把两个版本调到差不多一样响，对比前八秒。原来的工程留着。”

如果你已经在 Splice 同步了短 WAV，工具也能按时长和明暗找音色。它不会登录账号、下载素材或扣点。只在有使用权的情况下把素材放进作品。

## 还在研究什么

**电吉他慢速独奏最容易露出破绽。** 单音的尾巴可以很自然，换一根弦、跨几个音，仍会听出拼接感。我们在逐句听重拨、滑音和制音，特别留意吉他停下、人声接回的那一拍。公开示例用合成拨弦，部分实验需要另备真实录音。

钢琴换和弦时的踏板余音、管乐的换气，以及伴奏变薄时主唱突然显得很近，也是我们持续复听的地方。遇到问题，欢迎带一小段自写的音符和具体秒数来[提交反馈](CONTRIBUTING.md)。

请把个人录音、采样包、工程和密钥留在仓库外。客户端可能把路径、分析结果或试听片段发给模型服务商。原创代码采用 [MIT 许可](LICENSE)，第三方内容见[来源与授权](NOTICE.md)。
