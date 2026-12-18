# 织句 · PhraseWeave

**面向 REAPER 的本地编曲与混音审核工具，包含 Python 引擎、标准输入输出 MCP 服务和编曲 Skill。**

[English](README.md) · [制作工作流](WORKFLOW.zh-CN.md) · [混音研究](docs/MIX.zh-CN.md) · [授权和来源](NOTICE.md)

从一句听感反馈开始。比如“第一句人声太靠前”，先听主唱和乐队一起进入，撤掉可能抢位置的一层，再用相同响度对比。确认哪一种更自然之后，才写入独立的新工程。织句把乐谱、分轨和这些对照交给音乐人和智能体一起判断。

| 你听到什么 | 先用哪个工具 | 重点听什么 |
| --- | --- | --- |
| 节奏好像晚了一点 | `inspect_rhythm_alignment` | 比较实际发声和预期拍点，保留弱起与停顿 |
| 人声浮在伴奏上 | `inspect_mix_session` → `inspect_keyed_balance` | 分开判断人声音量和各组伴奏合起来的实际退让 |
| 独奏和乐队不搭 | `hear_role` | 对比有无独奏，听到下一句人声接回 |
| 导出后感觉又变了 | `delivery_check` | 重开实印版与制作版，核对文件与复听记录 |

## 仍在研究的薄弱点

**最难的是独奏电吉他。** 单个音的衰减已经可以单独控制，但慢速换弦、连续重拨、大跨度滑音、制音与句尾仍可能暴露拼接感。短扫弦放在乐队里容易掩盖问题。我们正在用完整慢句和撤去主奏的版本对照。公开版采用合成拨弦，真实触弦实验依赖额外的录音库。

钢琴换和弦时的踏板堆积、管乐换气和音头迟到、稀疏主歌的人声距离也需要继续听辨。数值达标无法证明听起来像真人。欢迎提交[能复现问题的小例子](CONTRIBUTING.md)。

## 用四小节跑通流程

使用 Python 3.12 和 POSIX 终端。已实测的桌面环境是 Apple 芯片 Mac 与 REAPER 7.86。首次安装需要联网。示例完全使用合成音色。

```sh
git clone https://github.com/Lim3277777/PhraseWeave.git
cd PhraseWeave
python3.12 -m venv .venv
.venv/bin/python -m pip install -r scripts/mcp-reqs.txt
.venv/bin/python scripts/demo.py
```

示例通过 MCP 写入电钢琴、贝斯和底鼓，生成主工程、含静音 MIDI 参考轨的制作工程、MIDI、M4A、源谱与分轨，随后检查频带重叠。终端会打印文件路径。先打开主工程试听。每次运行都会新建独立项目。

在 macOS 默认位置安装 REAPER 后，运行 `.venv/bin/python scripts/demo.py --mix`，可以继续制作第二版并实际渲染两份工程。最后显示等待人工复听是正常结果。

## 接入智能体

把下面的路径改成绝对路径。选择独立的空工作目录。默认目录是 `~/Music/PhraseWeave`，工程位于其下的 `projects`。输入音频按工作目录的相对路径指定。

```json
{
  "mcpServers": {
    "phraseweave": {
      "command": "/absolute/path/PhraseWeave/.venv/bin/python",
      "args": ["-I", "-B", "/absolute/path/PhraseWeave/scripts/music_mcp.py"],
      "env": {"PHRASEWEAVE_HOME": "/absolute/path/my-music-workspace"}
    }
  }
}
```

把 [SKILL.md](SKILL.md) 交给智能体。试着说“用织句听前八秒，先对比电钢琴和乐队的配合，再撤掉电钢琴听一次，暂时不改工程”。工具名使用英文，部分参数和输出标签使用中文。版本标识原样使用 `versions` 的返回值。

```sh
.venv/bin/python scripts/client.py versions
.venv/bin/python scripts/client.py production_workflow '{"section":4,"language":"zh"}'
.venv/bin/python scripts/verify_portable.py
.venv/bin/python -B -m unittest discover -s scripts -p 'check_*.py'
```

## 能力和边界

- **已包含**　乐句编辑、合成试听音色、节奏诊断、本地选材、对照试听、REAPER 导出和混音复核。
- **可选依赖**　宿主操作需 REAPER。指定的真实吉他库、分离及音高模型、采样乐器需另备。缺少对应素材的测试会明确跳过。仓库不含商业音源、模型权重或 DAW 安装包。
- **Splice**　`find_splice_sounds` 搜索本机同步的短 WAV，用来演奏新写的乐句。不访问账号，不自动下载或花点数。[选材步骤](WORKFLOW.zh-CN.md)。
- **隐私**　仅在独立目录处理可信工程。服务具有当前用户权限，连接的智能体可能将返回的路径、元数据和试听片段传给服务商。使用私人录音前先检查客户端权限。不要提交歌曲、缓存、密钥和素材许可凭证。

原创代码采用 MIT 许可证。外部数据及格式文件的来源与授权见 [NOTICE.md](NOTICE.md)。
