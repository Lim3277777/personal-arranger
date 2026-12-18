# 安装与连接 · Setup

[中文首页](../README.md) · [English](../README.en.md)

[下载源码 · Download ZIP](https://github.com/Lim3277777/personal-arranger/archive/refs/heads/main.zip)

解压后在项目目录运行示例。首次运行需要联网安装依赖。完成后播放 M4A，或用 REAPER 打开同名 RPP。示例使用合成音色，无需录音、Astra 或付费素材。

Extract the archive and run the demo from the project folder. The first run downloads dependencies. Play the M4A or open the matching RPP in REAPER. The demo uses synthesized sounds and runs without Astra or paid samples.

## MCP

Choose the block for your OS, replace the example paths with absolute paths, and merge the server entry into an MCP client that supports local stdio. Use a dedicated music folder. Your client supplies the model. Select Astra there if available. The server does not select a model or require a model API key.

根据系统选择下面一段配置，换成自己电脑上的绝对路径，再把 personal-arranger 这一项加入支持本地 stdio 的 MCP 客户端。保留已有的其他服务。模型由客户端提供，能选择 Astra 时在客户端选。请给歌曲单独建一个工作目录。

## Windows x64

Install Python 3.12 with the py launcher and double-click Windows.cmd. For a portable REAPER installation, replace ARRANGER_REAPER with its executable path. Omit that line for the default installation.

安装带 py 启动器的 Python 3.12，双击 Windows.cmd。使用便携版 REAPER 时填实际的 exe 地址。默认安装可省略 ARRANGER_REAPER。

```json
{
  "mcpServers": {
    "personal-arranger": {
      "command": "C:/MusicTools/personal-arranger/.venv/Scripts/python.exe",
      "args": ["-I", "-B", "-X", "utf8", "C:/MusicTools/personal-arranger/scripts/music_mcp.py"],
      "env": {
        "ARRANGER_HOME": "C:/MusicProjects/Studio",
        "ARRANGER_REAPER": "C:/Program Files/REAPER (x64)/reaper.exe"
      }
    }
  }
}
```

[Windows CI](https://github.com/Lim3277777/personal-arranger/actions/workflows/windows.yml) runs the launcher with a prepared Python environment, generates the demo and queries the catalog. Windows playback and JSFX rendering need a separate check in desktop REAPER. Live cursor inspection requires macOS.

Windows 云端测试在准备好的 Python 环境中运行启动脚本、导出示例并读取项目列表。Windows 桌面端实际播放和 JSFX 渲染还需要实机验证。读取当前播放位置仅支持 macOS。

## macOS

安装 Python 3.12，在项目目录运行下面三行。Install Python 3.12 and run these commands in the project folder.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r scripts/mcp-reqs.txt
.venv/bin/python scripts/demo.py
```

```json
{
  "mcpServers": {
    "personal-arranger": {
      "command": "/absolute/path/personal-arranger/.venv/bin/python",
      "args": ["-I", "-B", "-X", "utf8", "/absolute/path/personal-arranger/scripts/music_mcp.py"],
      "env": {"ARRANGER_HOME": "/absolute/path/Studio"}
    }
  }
}
```

With REAPER installed, run `.venv/bin/python scripts/demo.py --mix` to render and compare both sessions. Pending listening checks are expected. 安装 REAPER 后可以加上 `--mix` 渲染并核对两份工程。待复听的项目需实际听完再确认。

## Find the demo · 找到示例

By default, projects land in `~/Music/personal-arranger/projects`. To see that demo in your client, omit ARRANGER_HOME or point it at the same folder above projects. For a different workspace, run the demo again with the same environment variable set in your shell. Use ARRANGER_SPLICE for a custom local sample directory.

示例默认写入用户主目录下的 `Music/personal-arranger/projects`。想在客户端看到同一份示例，可省略 ARRANGER_HOME，或让它指向 projects 的上一级。自定义工作目录时，命令行和客户端要设置相同的环境变量。自定义 Splice 素材目录可设置 ARRANGER_SPLICE。

> Ask Astra to call `versions`, find Night Ferry and compare the mix with and without the electric piano over the first eight seconds. Keep the exact version ID returned by the server.
>
> 请 Astra 调用 `versions`，找到 Night Ferry，沿用返回的完整版本编号，试听前八秒有电钢琴和没电钢琴的区别。

## Developer checks · 开发者自检

From the repository root, replace PYTHON with `.venv/bin/python` or `.venv\Scripts\python.exe`. Some tests require additional recordings, model files or symlink privileges. The public demo requires none of them.

在仓库根目录将 PYTHON 换成上面的解释器路径。部分测试还需要外部录音、模型或符号链接权限。运行首页示例不需要这些资源。

```text
PYTHON -X utf8 scripts/client.py versions
PYTHON -X utf8 scripts/verify_portable.py
PYTHON -X utf8 -B -m unittest discover -s scripts -p "check_*.py"
```
