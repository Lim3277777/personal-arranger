# 已知问题 · Known issues

- **电吉他**　慢速独奏换弦、滑音和制音时，音与音之间可能有拼接感。
- **钢琴与管乐**　换和弦时踏板余音可能堆积，管乐换气后可能进得偏晚。
- **混音**　伴奏突然变薄时，人声容易显得太近。

Listen for disconnected notes in slow guitar solos, piano sustain spilling across chords, late wind entrances, and vocals that jump forward when the backing thins out. The public guitar uses synthesized plucks. Some experiments need additional recordings.

## Contributing · 参与研究

Please start with one reproducible musical failure. Include tempo, a small original note sequence, the instrument and articulation, section boundaries, expected phrasing, observed result and a command to reproduce it. Compare the baseline with one change. Report measurements, listening conditions and preference separately. A regression test should also preserve intentional silence. Run the checks in the [setup guide](docs/SETUP.md) and list any skipped fixtures.

欢迎优先提交慢速电吉他换弦、钢琴换踏板、管乐换气和主唱融合的反例。请附速度、自写音符、乐器、奏法、起止位置、预期听感、实际表现和复现命令。一次改变一个变量，测量、听音环境与偏好分开记录。按[安装指南](docs/SETUP.md)运行测试，注明跳过项。验证修复没有填掉有意的留白。

Do not attach private recordings, sample packs, exported sessions or credentials. Use generated signals or original score events that you may publish. State the source and terms of third-party material. 请勿提交私人录音、采样包、导出工程和凭证。仅使用可发布的合成信号或原创音符。
