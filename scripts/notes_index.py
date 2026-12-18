"""Extract relevant passages from the curated Chinese production notes. No network."""

from pathlib import Path
import re
import unicodedata

DOCS = Path(__file__).resolve().parent.parent / "references"
VOCAB = """大众接受度 复听 拨弦衰减 听觉阈值 可哼唱性 微时差 切分 音乐心理学 注意力 期待 预测 吉他连奏 推弦 记忆 盲测 自主听审 盲听 记忆点 声量 伴奏存在感 伴奏没印象 回答句 等响 主唱 记不住 astra xhigh extra high 钢琴太挤 鼓太平 人声回来太突然 回听 编辑轨 音量包络 发闷 量化 一千年以后 skibidi 圣所 声码器 人声编码器 音色库 splice reaper loopcloud 编曲创意 怎么操作 演奏润色 延音踏板 钢琴踏板 一个字一个字 按出来 框选 真人演奏 合奏 工程截图 参考片段 抖动 揉弦 参考分析 衰减 视频 DAWproject 同步试听 补偿推子 人声波形 跨软件 编辑 撤销 响度 四大件 伴奏 人性化 音源 表情 表情轨 力度 连弓 换弓 踩镲 底鼓 键盘 混音 声场 乐队 鼓手 句末 末音 哼唱 唐达 摇滚鼓 拍手 跺脚 反拍 正拍 重复 高低 记忆点 人声 原唱 歌手 留白 交接 独奏 情绪 绘画 编曲 电吉他 吉他 吉他连奏 连奏 换弦 鼓 踩镲 定音鼓 摆动 摇摆 放克 摇滚 民谣 爵士 爵士摇摆 灵魂乐 布鲁斯 嘻哈 说唱 华语 电子 电影 管弦电子 管弦乐 过门 木吉他 贝斯 失真 轻镲 木管 钢琴 电钢 管弦 合成器 低音 小提琴 中提琴 大提琴 单簧管 双簧管 圆号 萨克斯 钟琴 琵琶 笛子 短弓 铜管 弦乐 弦乐和竖琴 合唱 乐器 音色 音高 调式 音域 音区 旋律 节奏 律动 副歌 主歌 尾奏 走向 断奏 呼吸 混响 休止 停顿 再现 动机 短句 焦虑 隐忍 空旷 希望 敬畏 亲密 释然 决意 眷恋 喜悦 俏皮 反抗 科幻 人情味 松弛 辽阔 逼近 古筝 大调 小调 五声 大提 808 叙事节奏 句尾 收尾 拨弦 击弦 勾弦 连奏 轨道名 原唱 波形 强弱 音量曲线 反差""".split()
# Expand the symptom vocabulary before ranking. Keep project case studies
# available without treating them as default repair instructions.
VOCAB.extend(
    "guitarflow eq 侧链 压缩 总线 频率冲突 听觉遮蔽 动态压缩 母带 快句 慢句 solo 一两个音 主奏太碎 同音 八度 延音 重拨 换音 入场 抢音 齐停 回归 拥挤 清音 过渡 僵硬 断开 单音 机械感".split()
)
ALIASES = {
    "挤": "拥挤",
    "糊": "拥挤",
    "乱": "声部重叠",
    "打架": "声部重叠",
    "叠在一起": "声部重叠",
    "听不清": "遮蔽",
    "点出来": "逐音",
    "像机器": "机械感",
    "都一样": "力度相同",
    "一样响": "力度相同",
    "抢拍": "抢音",
    "很冲": "入场",
    "冲进": "入场",
    "插进": "入场",
    "一进来": "入场",
    "回来": "回归",
    "再进": "回归",
    "一起停": "齐停",
    "都停": "齐停",
    "全停": "齐停",
    "突然": "突兀",
    "哼一句": "哼唱",
    "哼一段": "哼唱",
    "哼个": "哼唱",
    "哼歌": "哼唱",
    "哼调": "哼唱",
    "哼一哼": "哼唱",
    "哼一个": "哼唱",
    "humming": "哼唱",
    "叮叮镲": "叮叮镲",
    "tat tong": "唐达",
    "tattong": "唐达",
    "唐達": "唐达",
    "林俊杰": "林俊杰",
    "jj": "林俊杰",
    "rnb": "r&b",
    "r＆b": "r&b",
    "r and b": "r&b",
    "r & b": "r&b",
    "节奏布鲁斯": "r&b",
    "neo-soul": "neo soul",
    "neosoul": "neo soul",
    "jazz": "爵士",
    "swing": "摇摆",
    "funk": "放克",
    "rock": "摇滚",
    "blues": "布鲁斯",
    "嘻哈": "说唱",
    "hip hop": "说唱",
    "hip-hop": "说唱",
    "bossa": "bossa nova",
    "巴萨诺瓦": "bossa nova",
    "荒凉": "空旷",
    "孤单": "孤独",
    "寂寞": "孤独",
    "宏大": "辽阔",
    "宏伟": "敬畏",
    "史诗": "辽阔",
    "宇宙": "辽阔",
    "银河": "辽阔",
    "机械": "脉冲",
    "人性": "人情味",
    "紧张": "逼近",
    "难过": "丧失",
    "悲伤": "眷恋",
    "温柔": "亲密",
    "放松": "松弛",
    "轻快": "俏皮",
    "音调": "调式",
    "断断续续": "衔接",
    "卡住": "卡住",
    "卡顿": "卡住",
    "不像连着": "连奏",
    "衔接": "交接",
    "拉长": "连奏",
    "别停": "继续",
    "空隙": "留白",
    "留空间": "留白",
    "留出空间": "留白",
    "尾音": "尾音",
    "鼓点": "脉冲",
    "填句": "短句",
    "弦乐团": "弦乐",
    "电音": "电子",
    "情歌": "抒情",
    "ballad": "抒情",
    "expression": "表情",
    "cc1": "力度",
    "cc11": "表情",
    "电钢琴": "电钢",
    "天地龙鳞": "天地龙鳞",
    "无声之上": "rise without a sound",
    "升四": "利底亚",
}


def norm(text):
    return unicodedata.normalize("NFKC", text).strip().casefold()


def terms(query):
    q = norm(query)[:320]
    if not q:
        raise ValueError("Supply a style, instrument, technique or emotion")
    if q in ("tat tong", "tattong", "唐達"):
        q = "唐达"
    exact = [w for w in re.split(r"[\s,、，。？!?！]+", q) if len(w) > 1 or w in VOCAB]
    words = [w for w in VOCAB if w in q] + [v for k, v in ALIASES.items() if k in q]
    words.extend(
        w
        for w in (
            "r&b",
            "neo soul",
            "bossa nova",
            "house",
            "trap",
            "techno",
            "uk garage",
            "rise without a sound",
            "shuffle",
            "boom bap",
        )
        if w in q
    )
    exact = [
        w for w in exact if not any(w != word and w in word.split() for word in words)
    ]
    return list(dict.fromkeys([q] + words + exact))[:36]


def search(query, limit=5):
    keys = terms(query)
    found = []
    for f in sorted(DOCS.glob("*.md")):
        if f.is_symlink() or not f.is_file():
            continue
        txt = f.read_text()
        title = txt.splitlines()[0].lstrip("# ")
        for section in re.split(r"\n(?=#{2,4} )", txt):
            if not section.strip() or (
                f.name == "guitar-performance.md"
                and len(section.strip().splitlines()) == 1
            ):
                continue
            heading = section.splitlines()[0].lstrip("# ")
            # Ignore URL matches (notably 'amp', 'band', and 'rock' in link paths).
            clean = re.sub(r"\(https?://[^)]+\)", "", section)
            body = norm(clean)
            terms_in = [k for k in keys if k in body]
            if not terms_in:
                continue

            def weight(w):
                return (2 if len(w) == 1 else 7) + (8 if w == keys[0] else 0)

            rank = sum(
                weight(k)
                + min(2, body.count(k))
                + (10 if k in norm(heading) else 0)
                + (3 if k in norm(title) else 0)
                for k in terms_in
            )
            if f.name == "astra-music.md" and not re.search(
                r"astra|extra|xhigh|gpt|github|开源|项目|案例|仓库|复刻|扒谱|工作流",
                norm(query),
            ):
                rank -= 40
            if f.name == "guitar-performance.md":
                if "音乐心理学" in query and "音乐心理学" in heading:
                    rank += 60
                # Keep style-specific answers ahead of general playing tips.
                if any(
                    k in query
                    for k in (
                        "音乐心理学",
                        "吉他连奏",
                        "推弦",
                        "注意力",
                        "盲测",
                        "拨弦分组",
                        "verify_performance",
                        "吉他断续",
                        "吉他生硬",
                        "主音吉他",
                    )
                ):
                    rank += 38
                elif any(k in query for k in ("爵士", "摇滚", "放克", "唐达", "民谣")):
                    rank -= 35
                else:
                    rank -= 12
            if f.name == "tat-tong.md":
                if "一千年以后" in heading and any(
                    k in keys for k in ("一千年以后", "人声编码器", "声码器", "reaper")
                ):
                    rank += 52
                if "《圣所》" in heading and ("圣所" in keys or "skibidi" in keys):
                    rank += 52
                if "可重复的原创试验" in heading and any(
                    k in keys for k in ("音色库", "splice", "loopcloud")
                ):
                    rank += 52
            if f.name == "tat-tong.md" and "唐达" in keys:
                rank += 14
                if heading == "唐达本人谈过什么":
                    rank += 14
                if "天地龙鳞" in keys and "天地龙鳞" in heading:
                    rank += 35
                if "林俊杰" in heading and (
                    "林俊杰" in keys or "rise without a sound" in keys
                ):
                    rank += 30
                if heading.startswith("唐达 Tat Tong") or heading == "证据边界":
                    rank -= 14
                if "鼓" in keys and "林俊杰" in heading:
                    rank += 15
            if f.name == "styles.md" and any(
                k in keys
                for k in (
                    "爵士",
                    "r&b",
                    "爵士摇摆",
                    "放克",
                    "bossa nova",
                    "neo soul",
                    "布鲁斯",
                    "摇滚",
                    "trap",
                    "house",
                    "techno",
                    "uk garage",
                )
            ):
                rank += 10
            if f.name == "continuity.md" and any(
                k in keys for k in ("衔接", "卡住", "连奏", "休止", "换弦")
            ):
                rank += 9
            if f.name == "playing.md" and any(
                k in keys
                for k in (
                    "怎么操作",
                    "演奏润色",
                    "钢琴踏板",
                    "一个字一个字",
                    "按出来",
                    "延音踏板",
                    "框选",
                )
            ):
                rank += 42
            if f.name == "players.md" and any(
                k in keys
                for k in (
                    "真人演奏",
                    "合奏",
                    "工程截图",
                    "参考片段",
                    "揉弦",
                    "参考分析",
                    "衰减",
                    "视频",
                )
            ):
                rank += 28
            if f.name == "narrative.md":
                if "原唱、和声" in heading and any(
                    k in keys for k in ("原唱", "强弱", "音量曲线", "和声", "反差")
                ):
                    rank += 26
                if "叙事节奏从" in heading and "叙事节奏" in keys:
                    rank += 20
                if "拨弦" in heading and any(
                    k in keys for k in ("句尾", "收尾", "拨弦", "波形", "勾弦")
                ):
                    rank += 20
            if f.name == "workbench.md" and any(
                k in keys
                for k in (
                    "同步试听",
                    "补偿推子",
                    "人声波形",
                    "跨软件",
                    "撤销",
                    "响度",
                    "dawproject",
                )
            ):
                rank += 36
            if f.name == "emotion.md" and heading == "按场景选材料":
                rank += 4
            # Centre on the highest relevance paragraph and keep links intact.
            paras = section.splitlines()

            def relevance(p):
                a = norm(re.sub(r"\(https?://[^)]+\)", "", p))
                return sum(weight(k) for k in terms_in if k in a)

            i = max(range(len(paras)), key=lambda j: relevance(paras[j]))
            if i == 0:
                i = 1 if len(paras) > 1 else 0
            start = i
            end = i + 1
            while end < len(paras) and len("\n".join(paras[start : end + 1])) <= 1050:
                end += 1
            while start and len("\n".join(paras[start - 1 : end])) <= 1320:
                start -= 1
            snippet = "\n".join(paras[start:end]).strip()
            links = list(
                dict.fromkeys(
                    re.findall(r"https?://[^ )\n>]+", snippet + "\n" + section)
                )
            )[:5]
            found.append(
                (
                    rank,
                    dict(
                        reference=f.name, heading=heading, excerpt=snippet, links=links
                    ),
                )
            )
    return {
        "sections": [
            r[1] for r in sorted(found, key=lambda x: -x[0])[: min(max(1, limit), 8)]
        ]
    }
