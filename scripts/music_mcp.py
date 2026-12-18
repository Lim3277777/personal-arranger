"""Local stdio interface for the arrangement workspace. No UI, network listener or shell."""

from pathlib import Path
import sys
import json
import threading
import tempfile
import asyncio
import copy
import os
from typing import Literal
import shutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
import workbench as wb
import phrase_core as pc
import refrain
import string_line
import guitar_take
import lead_arc
import lead_trials
import piano_touch
import foreground
import sound_scene
from listening import Excerpt
from timing_review import TimingPlan

HOME = (
    Path(os.getenv("ARRANGER_HOME") or Path.home() / "Music" / "personal-arranger")
    .expanduser()
    .resolve()
)
ROOT = HOME / "projects"
if ROOT.is_symlink() or HOME == Path.home() or HOME == HOME.parent:
    raise ValueError("Choose a dedicated music workspace")
if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
RENDER_LOCK = threading.Lock()
app = FastMCP(
    "Personal Arranger",
    instructions=(
        "Personal Arranger. Work locally, preview changes and preserve originals. Use production_workflow for guidance. 用 versions 选准作品，区分分析、试听和制作。保留用户喜欢的部分，按请求限定改动。"
        "先听目标时间窗，指出这句谁是主角。记忆点问题先听陈述与回收、再用 hear_role 撤轨对照。从零重写仅带入指定输入和时间线。用 production_workflow 读取制作步骤。独奏自然、合奏突兀时，用 inspect_instrument_pass 指定 foreground 找同音重拨，"
        "先比较原版和减法方案。主奏先用 inspect_lead_choices 和 hear_lead_choice 对比快句与留白。乐句内部换音再查 inspect_guitar_joins。先用 inspect_reference_sync 对照原录音，再用 inspect_rhythm_alignment 核对谱面，包络只用于定位，再听分轨。钢琴重叠查 inspect_piano_touch。混音查 inspect_mix_session。按需查 arranging_notes。"
        "有制作请求才写新版，核对源谱、实印音频、制作版与段外一致性。双工程交付前调用 delivery_check。已知问题未修复并复听通过时继续返工，任何改动使上轮审核失效。"
    ),
    log_level="WARNING",
)
read = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
create = ToolAnnotations(
    readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False
)


def child(p, root=None):
    if root is None:
        root = ROOT
    q = p.resolve(strict=True)
    if not q.is_relative_to(root):
        raise ValueError("Outside the local arrangement library")
    return q


def catalog():
    for p in sorted(ROOT.glob("*/*/*源谱.json")):
        if (
            p.parent.name.startswith(".")
            or p.parent.parent.name.startswith(".")
            or p.is_symlink()
            or p.parent.is_symlink()
            or p.parent.parent.is_symlink()
        ):
            continue
        if not p.is_file() or p.stat().st_size > 40_000_000:
            continue
        yield str(p.relative_to(ROOT)), p


def get(version):
    f = dict(catalog()).get(version)
    if not f:
        raise ValueError("Unknown version. Use versions() for the exact relative ID.")
    path = child(f)
    s = json.loads(path.read_text())
    if not 0 < len(s["tracks"]) <= 100:
        raise ValueError("Check track count")
    return path, s


def project_for(path):
    files = [
        f
        for f in path.parent.iterdir()
        if f.suffix.lower() == ".rpp" and f.is_file() and not f.is_symlink()
    ]
    if len(files) > 1:
        raise ValueError("Use one RPP per score")
    return child(files[0]) if files else None


@app.tool(annotations=read)
def versions() -> dict:
    """List score and REAPER version IDs. 列出音乐文件夹内的源谱和 REAPER 工程。"""
    scores = []
    for v, p in catalog():
        hosts = ["REAPER"] if project_for(p) else []
        scores.append(dict(version=v, project=bool(hosts), hosts=hosts))
    return dict(scores=scores)


@app.tool(annotations=read)
def inspect_bar(version: str, bar: int, beat: float = 1.0, bars: int = 1) -> dict:
    """Inspect energy around a bar and beat. 按 REAPER 小节与拍号检查该处的起音、跨小节持续音和各分轨音量。以 1 为起点，最多八小节。"""
    import continuity

    p, s = get(version)
    return continuity.measure(s, project_for(p), bar, beat, bars)


@app.tool(annotations=read)
def compare_bars(before: str, after: str, bar: int, bars: int = 1) -> dict:
    """Compare matching bars with a shared tempo and meter. 按同一小节对比两份相同速度和拍号的已保存工程。使用分轨求和，dBFS 为未加权 RMS。"""
    rows = []
    for v in [before, after]:
        p, s = get(v)
        if not project_for(p):
            raise ValueError("Both versions need embedded WAVs")
        r = inspect_bar(v, bar, 1, bars)
        rows.append(
            {
                k: r[k]
                for k in (
                    "second",
                    "end",
                    "bpm",
                    "mix_dbfs",
                    "quietest_dbfs",
                    "quietest_at",
                    "window_seconds",
                    "windows_dbfs",
                )
            }
        )
        rows[-1]["meter"] = s.get("meter", [4, 4])
    a, b = rows
    if a["bpm"] != b["bpm"] or a["meter"] != b["meter"] or a["end"] != b["end"]:
        raise ValueError("Compare matching meters, tempo and range")
    return {
        "bar": bar,
        "before": a,
        "after": b,
        "quietest_change_db": round(b["quietest_dbfs"] - a["quietest_dbfs"], 2),
    }


@app.tool(annotations=read)
def inspect_story(version: str, second: float, window: float = 0.5) -> dict:
    """Inspect active parts and handoffs near a time in seconds. 检查叙事节奏。查某个秒数前后各 0.1 至 8 秒的混音、交接声部、鼓点、下一句及电平变化。仅用工程分轨。"""
    import continuity

    path, s = get(version)
    return continuity.story(s, project_for(path), second, window)


@app.tool(annotations=read)
def check_phrasing(version: str) -> dict:
    """Find possible guitar gaps and missing drum accents. 查整首节奏吉他换弦掉音、鼓点叠打、约定拍点遗漏、休止尾巴和音量断层。结果是需听辨的位置。"""
    import continuity

    p, s = get(version)
    return continuity.audit(s, project_for(p))


@app.tool(annotations=read)
def arranging_notes(query: str, limit: int = 5) -> dict:
    """Search the local Chinese arrangement notes. 查询本地曲风、情绪、配器与创作案例。支持中文整句及风格关键词，返回资料段落和相关来源。"""
    import notes_index

    return notes_index.search(query, limit)


@app.tool(annotations=read, structured_output=False)
def production_workflow(section: int = 0, language: Literal["en", "zh"] = "en") -> dict:
    """Read the workflow in en or zh, section 0 for the index. 读取制作流程。0 为目录，1 输入，2 选材，3 演奏，4 交付，5 示例，6 开源边界。"""
    parts = (
        (HERE.parent / ("WORKFLOW.md" if language == "en" else "WORKFLOW.zh-CN.md"))
        .read_text(encoding="utf-8")
        .split("\n## ")
    )
    if not 0 <= section < len(parts):
        raise ValueError("Unknown workflow section")
    if section == 0:
        return dict(intro=parts[0], sections=[p.splitlines()[0] for p in parts[1:]])
    return dict(section=section, text=parts[section])


@app.tool(annotations=read, structured_output=False)
def inspect_reference_sync(version: str, timing: TimingPlan) -> dict:
    """Compare printed drums and vocals to original seconds and scan sustained phrases for gaps. 复核原录音与实印节奏、主唱漂移、连奏断音。只读，轨号从 1 起，参考 WAV 放在项目库根目录。见 production_workflow(4)。"""
    import timing_review

    path, score = get(version)
    return timing_review.inspect(ROOT, project_for(path), score, timing)


@app.tool(annotations=read, structured_output=False)
def delivery_check(
    version: str,
    rounds: list[dict] | None = None,
    issues: list[dict] | None = None,
    spans: list[list[float]] | None = None,
    timing: TimingPlan | None = None,
) -> dict:
    """Check the mixed revision and rerun the timing plan. 先空查 revision，提交 timing 和复听记录。无独立参考时记录手工对照原因。见 production_workflow(4)。"""
    import delivery_review
    import timing_review

    path, score = get(version)
    status = delivery_review.review(path, score, rounds or [], issues or [], spans)
    report = timing_review.inspect(ROOT, project_for(path), score, timing) if timing else None
    return timing_review.verify(status, rounds or [], report, score["duration"])


@app.tool(annotations=create)
def preview_transition(
    before: str, after: str, bar: int, bars_before: int = 3, bars_after: int = 3
) -> dict:
    """Write a before and after transition excerpt. 生成同一首歌的交接试听。第一段旧版，静音 0.75 秒，第二段新版。保留原相对响度，另存于 after 版本。"""
    import preview

    a, s = get(before)
    b, t = get(after)
    if a == b or a.parent.parent != b.parent.parent:
        raise ValueError("Choose two versions of the same song")
    return preview.compare(
        (s, project_for(a)), (t, project_for(b)), b.parent, bar, bars_before, bars_after
    )


@app.tool(annotations=create)
def connect_guitar(
    version: str, track: int, start: float, end: float, max_gap_beats: float = 0.55
) -> dict:
    """Extend small gaps in a selected guitar passage. 仅在指定秒数内延长一条吉他的短缝，保留闷音与明确休止。另存草稿源谱和 MIDI，不覆盖原件，不修改原工程。"""
    import phrasing as ph, continuity as c

    path, s = get(version)
    if not 1 <= track <= len(s["tracks"]) or not 0.01 <= max_gap_beats <= 0.8:
        raise ValueError("Check track number or gap")
    tr = s["tracks"][track - 1]
    if tr.get("amp") not in ("glass", "crunch", "lead") or not tr.get("notes"):
        raise ValueError("Select a guitar track")
    if "strokes" in tr.get("flow", {}):
        raise ValueError("Edit existing strokes with guitar_performance")
    tmp = copy.deepcopy(tr)
    flow = tmp.setdefault("flow", {})
    flow.update(sustain=[[start, end]], max_gap_beats=max_gap_beats)
    ph.validate(tmp, s["duration"])
    count = ph.connect(tmp, s["bpm"])
    if not count:
        return {"modified_notes": 0}
    tr["notes"] = tmp["notes"]
    new = tr.setdefault("flow", {})
    new["guitar"] = True
    pairs = sorted(new.get("sustain", []) + [[start, end]])
    joined = []
    for x, y in pairs:
        if joined and x <= joined[-1][1]:
            joined[-1][1] = max(y, joined[-1][1])
        else:
            joined.append([x, y])
    new["sustain"] = joined
    ph.validate(tr, s["duration"])
    for row in s["tracks"]:
        if "audio" in row:
            checked_audio(path, row)
    c.grid(s)
    return {"modified_notes": count, "version": draft(path, s, "吉他衔接")}


def draft(path, s, title):
    import studio

    wb.check(s)
    audio = [
        (tr, child(path.parent / tr["audio"], path.parent.parent))
        for tr in s["tracks"]
        if "audio" in tr
    ]
    for tr, _ in audio:
        checked_audio(path, tr)
    if s.get("source_policy") == "voice_only":
        for track in s["tracks"]:
            if "audio" not in track and track.get("notes"):
                track.setdefault("origin", "new_score")
    s.pop("daw_trim_db", None)
    s["revision"] = {"parent": str(path.relative_to(ROOT)), "edit": title}
    out = Path(tempfile.mkdtemp(dir=path.parent.parent, prefix=".draft-"))
    final = out.with_name("草稿-" + out.name.split("-", 1)[1])
    try:
        for tr, wav in audio:
            tr["audio"] = os.path.relpath(wav, final)
        dst = out / (title + "源谱.json")
        studio.midi(out / (title + ".mid"), s)
        studio.dump(dst, s)
        if dst.stat().st_size > 40_000_000 or final.exists():
            raise ValueError("Draft size or name conflict")
        out.rename(final)
    except BaseException:
        shutil.rmtree(out, ignore_errors=True)
        raise
    return str((final / dst.name).relative_to(ROOT))


@app.tool(annotations=create)
def guitar_performance(
    version: str, track: int, max_gap_ms: float = 18, strokes: list[dict] | None = None
) -> dict:
    """Plan monophonic guitar strokes and same-string transitions. 为单音电吉他写同弦连奏和分句。可传入完整 strokes 或生成保守建议。新建草稿，不覆盖工程。"""
    import performance as perf, studio, phrasing

    path, s = get(version)
    if not 1 <= track <= len(s["tracks"]):
        raise ValueError("Check track")
    tr = s["tracks"][track - 1]
    if tr.get("amp") not in ("lead", "glass") or not tr.get("notes") or "audio" in tr:
        raise ValueError("Select a lead or clean guitar")
    studio.notes(tr)
    phrasing.validate(tr, s["duration"])
    if strokes is not None:
        tr.pop("auto_touch", None)
        tr.setdefault("flow", {}).update(strokes=strokes, guitar=True)
        perf.groups(tr)
    else:
        strokes = perf.plan(tr, max_gap_ms)
        tr["auto_touch"] = True
    return dict(
        version=draft(path, s, "吉他奏法"),
        picks=len(strokes),
        notes=len(tr["notes"]),
        strokes=strokes[:100],
    )


@app.tool(annotations=read)
def inspect_guitar(version: str, track: int) -> dict:
    """Measure plucks, strums and release timing in stems. 检查实印分轨。分开计算扫弦、右手拨弦与左手连奏，提示重复音头、提前收音和旧休止冲突。"""
    import performance as perf, continuity

    path, s = get(version)
    if not 1 <= track <= len(s["tracks"]):
        raise ValueError("Check track")
    tr = s["tracks"][track - 1]
    band = project_for(path)
    if not band:
        raise ValueError("Need a printed REAPER version")
    if (
        tr.get("strums")
        or tr.get("string_lines")
        or tr.get("instrument") in ("power", "double", "clean")
    ):
        import string_audit

        return string_audit.audit(tr, continuity.printed(s, band)[track - 1])
    if tr.get("amp") not in ("lead", "glass"):
        raise ValueError("Select a guitar")
    return perf.inspect(tr, continuity.printed(s, band)[track - 1])


@app.tool(annotations=create)
def shape_dynamics(
    version: str, tracks: list[int], points_db: list[list[float]]
) -> dict:
    """Replace selected level curves with time and dB pairs. 为选中轨道重写整条分贝曲线。用 [秒, dB] 数组，首尾补零分贝可局部调整。仅建草稿，保留歌词时间与音高。"""
    import performance as perf

    path, s = get(version)
    perf.curve(points_db, s["duration"])
    if (
        not tracks
        or len(set(tracks)) != len(tracks)
        or not all(1 <= j <= len(s["tracks"]) for j in tracks)
    ):
        raise ValueError("Check track numbers")
    for j in tracks:
        s["tracks"][j - 1]["ride_db"] = points_db
    return dict(
        version=draft(path, s, "分句强弱"), tracks=tracks, points=len(points_db)
    )


def checked_audio(p, tr):
    import soundfile as sf

    wav = child(p.parent / tr["audio"], p.parent.parent)
    if (
        not wav.is_file()
        or wav.suffix.lower() != ".wav"
        or sf.info(wav).format not in ("WAV", "WAVEX")
        or sf.info(wav).duration > 1800
    ):
        raise ValueError("Use local printed WAV in the same song folder")


@app.tool(annotations=create)
def express_strings(
    version: str, amount: float = 0.9, tracks: list[int] | None = None
) -> dict:
    """Plan sustained strings with bow changes, CC1 and CC11. 给长弓提琴分声部写连弓、换弓、CC1 力度层与 CC11 表情，保留短弓和已有控制。生成源谱和 MIDI 草稿。"""
    import bowing

    p, s = get(version)
    r = bowing.arrange(s, amount, tracks)
    return dict(
        version=draft(p, s, "弦乐表情"), parts={str(i): v for i, v in r.items()}
    )


@app.tool(annotations=read)
def inspect_landing(version: str, track: int, second: float) -> dict:
    """Measure a phrase ending near a given time. 取指定秒数附近有换气的乐句末音，测量前音、末音和尾响相对于其余乐器的电平。轨号从 1 开始。"""
    import ensemble

    p, s = get(version)
    return ensemble.last_note(s, project_for(p), track, second)


@app.tool(annotations=read)
def inspect_ensemble(version: str) -> dict:
    """Review core roles, accent repetition and rhythm alignment. 核对四大件、四小节重音复刻、底鼓与贝斯、扫弦时差及各提琴组的表情。"""
    import ensemble

    _, s = get(version)
    return ensemble.report(s)


@app.tool(annotations=create)
def arrange_foundation(
    version: str,
    profile: str = "soft",
    amount: float = 0.8,
    sections: list[list[float | str]] | None = None,
) -> dict:
    """Generate a rhythm section draft. 生成四大件演奏草稿。鼓、贝斯、吉他、键盘先配合，保留其余声部。sections 按 [秒, soft/drive/pocket] 分段。"""
    import ensemble

    p, s = get(version)
    r = ensemble.select_band(s, profile, amount, sections)
    return {"version": draft(p, s, "四大件"), "check": r}


@app.tool(annotations=create)
async def render_foundation(version: str) -> dict:
    """Render drums, bass, guitar and keys. 只导出鼓、贝斯、吉他和键盘的音频及 MIDI，检查主干，不自动加入人声、弦乐和音效。"""
    return await export_score(version, True)


@app.tool(annotations=create)
async def render_version(version: str) -> dict:
    """Render stems and the complete version. 在版本目录生成整曲试听、分轨与 MIDI。"""
    return await export_score(version, False)


async def export_score(version, core):
    """从已有可信源谱导出新试听、MIDI、WAV 和分轨。仅在用户要制作时调用，生成独立导出目录，不写旧工程。"""
    import continuity, studio

    p, s = get(version)
    continuity.grid(s)
    if core:
        import ensemble

        s = ensemble.core_view(s)
    if s["duration"] > 900:
        raise ValueError("Split very long projects before rendering")
    for tr in s["tracks"]:
        if "audio" in tr:
            checked_audio(p, tr)
    dest = Path(tempfile.mkdtemp(dir=p.parent, prefix="导出-"))

    def render():
        # The local synth shares the room buffer size and per-track random seed.
        with RENDER_LOCK:
            return studio.render(p, dest, score=s)

    def safe_render():
        try:
            r = render()
            studio.dump(dest / "report.json", r)
            return r
        except BaseException:
            shutil.rmtree(dest, ignore_errors=True)
            raise

    r = await asyncio.to_thread(safe_render)
    return {
        "export": str(dest),
        "duration": r["seconds"],
        "tracks": len(r["tracks"]),
        "peak": r["peak"],
        "sum_error": r["sum_error"],
    }


@app.tool(annotations=read)
def score_view(
    version: str | None = None,
    start_bar: int = 1,
    bars: int = 4,
    tracks: list[int] | None = None,
) -> dict:
    """List instruments or inspect selected bars of a version. 无版本时列可演奏音色代码。带版本列角色、标记、曲速、撤销来源。指定轨号可展开 1–16 小节，包含跨拍持续音。"""
    return wb.overview(get(version)[1] if version else None, start_bar, bars, tracks)


@app.tool(annotations=create)
async def new_project(
    title: str,
    bpm: float = 92,
    bars: int = 8,
    meter: list[int] | None = None,
    parts: list[wb.Part] | None = None,
    source: str | None = None,
    kind: Literal["hum", "midi", "audio"] = "hum",
    voice: str = "pf",
    chords: list[str] | None = None,
    sections: list[wb.Section] | None = None,
    style: Literal["soft", "pocket", "drive"] = "soft",
    seed: int = 1130,
) -> dict:
    """Create a score from parts, chords or a local source. Hum mode needs external dependencies. 新建独立歌曲。给 parts 音符、每小节一个和弦或ARRANGER_HOME 下相对路径。hum 识别单声哼唱，audio 保留录音，midi 读固定速度。只给和弦也可生成四大件。"""

    def run():
        with RENDER_LOCK:
            result = wb.build(
                ROOT,
                title,
                bpm,
                bars,
                meter or [4, 4],
                parts,
                source,
                kind,
                voice,
                seed,
                chords,
                [a.model_dump() for a in sections or []] or None,
                style,
            )
            v = str(result.pop("path").relative_to(ROOT))
            return dict(version=v, score=score_view(v), **result)

    return await asyncio.to_thread(run)


@app.tool(annotations=create)
def write_parts(version: str, parts: list[wb.Part]) -> dict:
    """Add parts with notes [bar, beat, length in beats, MIDI pitch, velocity] starting at bar and beat 1. 按小节添加新声部，如高潮的大提琴对位。每音 [小节,拍,时长拍数,MIDI音高,力度]。默认自动规划弓法或吉他触弦。"""
    p, s = get(version)
    if not parts or len(parts) > 64:
        raise ValueError("Provide 1–64 parts")
    for part in parts:
        wb.add_part(s, part)
    return dict(
        version=draft(p, s, "配器"),
        added=[q["name"] for q in s["tracks"][-len(parts) :]],
    )


@app.tool(annotations=create)
def compose_band(
    version: str,
    chords: list[str] | None = None,
    sections: list[wb.Section] | None = None,
    melody_track: int | None = None,
    style: Literal["soft", "pocket", "drive"] = "soft",
    amount: float = 0.8,
) -> dict:
    """Write band parts under an existing melody or chords. 在旋律或和弦上实际创作四大件，固定4/4。每小节一和弦，未给时从单声旋律估算。分段给 bar、style 和 0–1 energy。"""
    p, s = get(version)
    r = wb.compose(
        s,
        chords,
        [x.model_dump() for x in sections or []] or None,
        melody_track,
        style,
        amount,
    )
    return dict(version=draft(p, s, "伴奏"), **r)


@app.tool(annotations=create)
def edit_passage(version: str, changes: list[wb.Change]) -> dict:
    """Apply a batch of edits atomically to a draft. 一批修改同成同败。按音头选定 [start_bar.start_beat,end_bar.end_beat)，支持 gain 增减、swell 渐强回收、velocity 倍率、transpose 半音和 replace 写音。整轨支持 instrument、guitar_touch、bow、mute、unmute。"""
    p, s = get(version)
    wb.edit(s, changes)
    return dict(
        version=draft(p, s, "修订"),
        previous=version,
        operations=[q.op for q in changes],
    )


@app.tool(annotations=read)
def undo_edit(version: str) -> dict:
    """Return to the parent editable version. 撤回到同曲上一个可编辑版本。无损、无需重渲染，后续用返回的 version，当前分支保留以重做。"""
    p, s = get(version)
    parent = s.get("revision", {}).get("parent")
    if (
        not parent
        or get(parent)[0].parent.parent != p.parent.parent
        or version == parent
    ):
        raise ValueError("No source revision in the same song")
    return dict(version=parent, redo=version)


def material(p, s, tmp):
    import studio

    folder = project_for(p)
    if folder:
        return folder
    wb.check(s)
    for t in s["tracks"]:
        if "audio" in t:
            checked_audio(p, t)
    tmp.mkdir()
    studio.render(p, tmp, s)
    return tmp / "stems"


@app.tool(annotations=read)
async def inspect_levels(version: str, target_dbfs: float = -6) -> dict:
    """Measure peak, active RMS and full-scale samples by track. 实测每轨峰值、活跃时段 RMS、满幅采样数量、文件增益和反向推子建议。未打印的草稿临时合成，自动清除。"""
    import daw

    p, s = get(version)

    def run():
        with RENDER_LOCK, tempfile.TemporaryDirectory(dir=p.parent) as t:
            return daw.measure(s, material(p, s, Path(t) / "printed"), target_dbfs)

    return await asyncio.to_thread(run)


@app.tool(annotations=create)
async def audition(
    version: str,
    first_bar: int = 1,
    bars: int = 4,
    compare_to: str | None = None,
    tracks: list[int] | None = None,
    match_rms: bool = True,
) -> dict:
    """Preview tracks or the mix for up to 45 seconds. 单轨或全曲试听最多 45 秒。有 compare_to 时先旧后新，中间 0.75 秒，默认按片段 RMS 衰减较响版本，比较强弱可关闭。仅保留 M4A。"""
    import continuity as c

    p, s = get(version)
    n, beat = c.grid(s)
    start = c.time_at(s, first_bar)
    if not 1 <= bars <= 32:
        raise ValueError("Choose 1–32 bars")
    items = [get(compare_to), (p, s)] if compare_to else [(p, s)]
    end = min([start + n * beat * bars] + [x[1]["duration"] for x in items])
    if not 0.2 < end - start <= 45 or any(
        q.parent.parent != p.parent.parent
        or c.grid(sc) != (n, beat)
        or sc["bpm"] != s["bpm"]
        for q, sc in items
    ):
        raise ValueError("Use the same grid and song for a passage of up to 45 seconds")

    def run():
        with (
            RENDER_LOCK,
            tempfile.TemporaryDirectory(dir=p.parent, prefix=".listen-") as td,
        ):
            tmp = Path(td)
            clips = []
            for i, (q, sc) in enumerate(items):
                folder = material(q, sc, tmp / str(i))
                clips.append(
                    wb.mix_excerpt(sc, c.printed(sc, folder), tracks, start, end)
                )
            output = tmp / "listen.m4a"
            info = wb.listen(clips, output, match_rms)
            dst = p.parent / (
                ("对比" if compare_to else "试听")
                + f" 第{first_bar}小节 "
                + tmp.name[-6:]
                + ".m4a"
            )
            if dst.exists():
                raise FileExistsError(dst)
            output.rename(dst)
            info.update(
                path=str(dst),
                start=start,
                end=end,
                order=[compare_to, version] if compare_to else [version],
            )
            return info

    return await asyncio.to_thread(run)


@app.tool(annotations=create)
async def export_project(
    version: str,
    target_dbfs: float = -6,
    format: Literal["dawproject"] = "dawproject",
) -> dict:
    """Export an editable DAWproject session. 输出 DAWproject 可编辑工程，含补偿推子、分轨、静音音符轨及表情。原生工程请使用 export_reaper。"""
    import daw, studio

    p, s = get(version)

    def run():
        with (
            RENDER_LOCK,
            tempfile.TemporaryDirectory(dir=p.parent, prefix=".mix-") as td,
        ):
            tmp = Path(td)
            folder = material(p, s, tmp / "render")
            master = (
                None
                if folder.suffix.lower() == ".rpp"
                else next(folder.parent.glob("*.wav"))
            )
            if format == "dawproject":
                dst = p.parent / (studio.safe(s["title"]) + ".dawproject")
                if dst.exists():
                    dst = dst.with_name(dst.stem + " " + tmp.name[-6:] + dst.suffix)
                obj = daw.package(
                    s, folder, tmp / "export.dawproject", master, target_dbfs
                )
                if dst.exists():
                    raise FileExistsError(dst)
                (tmp / "export.dawproject").rename(dst)
                obj.update(path=str(dst))
                return obj
            raise ValueError("Use dawproject")

    return await asyncio.to_thread(run)


@app.tool(annotations=read)
async def review_mix(version: str, voice_track: int | None = None) -> dict:
    """Check loudness, true peak and mono balance. 制作复核。测真实响度和真峰值、单声道折叠、人声对整组伴奏、各鼓件力度与提琴表情；仅提示要听的位置，不给审美打分。"""
    import review

    p, s = get(version)

    def run():
        with RENDER_LOCK, tempfile.TemporaryDirectory(dir=p.parent) as t:
            return review.review(s, material(p, s, Path(t) / "printed"), voice_track)

    return await asyncio.to_thread(run)


@app.tool(annotations=create)
async def listening_test(
    before: str, after: str, passages: list[Excerpt], match_rms: bool = True
) -> dict:
    """Create a local A/B listening page. 输出一个离线 A/B 试听网页，支持同一秒交叉切换和循环。passages 为 label、start 秒、end 秒、可选 tracks 轨号。无录音或上传。"""
    import listening

    a, s = get(before)
    b, t = get(after)
    if a == b or a.parent.parent != b.parent.parent:
        raise ValueError("Select two versions of one song")

    def run():
        with (
            RENDER_LOCK,
            tempfile.TemporaryDirectory(dir=b.parent, prefix=".ab-") as td,
        ):
            tmp = Path(td)
            first = material(a, s, tmp / "a")
            second = material(b, t, tmp / "b")
            report = listening.save(
                (s, first), (t, second), passages, tmp / "ab.html", match_rms
            )
            dest = b.parent / "同步试听.html"
            if dest.exists():
                dest = dest.with_name("同步试听 " + tmp.name[-6:] + ".html")
            if dest.exists():
                raise FileExistsError(dest)
            (tmp / "ab.html").rename(dest)
            report.update(path=str(dest))
            return report

    return await asyncio.to_thread(run)


@app.tool(annotations=read)
async def study_reference(source: str, start: float = 0, seconds: float = 16) -> dict:
    """Inspect the envelope of a workspace recording. 读ARRANGER_HOME下相对路径的本地音视频，按秒选片段，提取八段强弱与起音、衰减线索。无转谱或上传。"""
    import musicians

    if Path(source).is_absolute():
        raise ValueError("Use a path relative to 音乐")
    f = child(ROOT.parent / source, ROOT.parent)
    if (
        not f.is_file()
        or f.is_relative_to(ROOT.parent / "编曲工具")
        or f.suffix.lower()
        not in {
            ".mp4",
            ".m4v",
            ".m4a",
            ".mov",
            ".mkv",
            ".webm",
            ".mp3",
            ".wav",
            ".aiff",
            ".aif",
            ".ogg",
            ".flac",
            ".aac",
            ".caf",
        }
    ):
        raise ValueError("Choose a local music or video file")
    return await asyncio.to_thread(musicians.reference, f, start, seconds)


class ReferenceArc(wb.Strict):
    start: float
    end: float
    relative_arc_db: list[float]


@app.tool(annotations=create)
def prepare_performance(
    version: str,
    amount: float = 0.85,
    lead_track: int | None = None,
    style: Literal["soft", "pocket", "drive"] = "soft",
    contrast: float = 1.0,
    scene: ReferenceArc | None = None,
) -> dict:
    """Combine rhythm, articulation and expression in a draft. 将四大件、奏法衔接、合奏主次及表情写入新草稿。保留已有弓法、拨弦、休止和录音。lead_track 可指定全曲主角，默认沿用 story。scene 可传目标起止秒和 study_reference 的八个 relative_arc_db 值，最多调整伴奏 ±2.5 dB。"""
    import musicians

    p, s = get(version)
    wb.check(s)
    result = musicians.shape(s, amount, lead_track, style, contrast)
    if scene is not None:
        musicians.arc(s, scene.start, scene.end, scene.relative_arc_db)
    version_id = draft(p, s, "合奏")
    return dict(
        version=version_id,
        performance=result,
        next_steps=["rehearsal_check", "listening_test", "export_project"],
    )


@app.tool(annotations=read)
async def rehearsal_check(
    version: str, voice_track: int | None = None, target_dbfs: float = -6
) -> dict:
    """Render and review levels, accents and releases. 一次渲染核对实际电平、鼓和镲重音、演奏动作、表情、总线与人声平衡。仅做验收，不覆盖工程。"""
    import review, daw, musicians

    p, s = get(version)

    def run():
        with (
            RENDER_LOCK,
            tempfile.TemporaryDirectory(dir=p.parent, prefix=".check-") as td,
        ):
            folder = material(p, s, Path(td) / "mix")
            levels = daw.measure(s, folder, target_dbfs)
            r = review.review(s, folder, voice_track)
            r["guitar_joins"] = musicians.transitions(s, folder)
            r["levels"] = levels["tracks"]
            r["performance"] = s.get("musicians")
            r["bus_settings"] = s.get("ensemble")
            r["controls"] = [
                dict(
                    track=i,
                    bows=len(t.get("bow", [])),
                    expression=sum(c == 11 for _, c, _ in t.get("cc", [])),
                    focus_points=len(t.get("focus_db", [])),
                )
                for i, t in enumerate(s["tracks"], 1)
            ]
            r["calibration"] = {
                k: v
                for k, v in musicians.calibration().items()
                if k in ("source", "notes", "players", "files")
            }
            return r

    return await asyncio.to_thread(run)


@app.tool(annotations=create)
def smooth_take(version: str, tracks: list[int], strength: float = 0.85) -> dict:
    """Polish playing while preserving the score. 只润色已有演奏。保持起音、音高、音符数量和配器。选电吉他、钢琴、长弓弦乐或鼓的轨号，力度为 0.1–1。保留原始版本。"""
    import touchup

    p, s = get(version)
    wb.check(s)
    report = touchup.polish(s, tracks, strength)
    if all(x.get("unchanged") for x in report):
        return dict(version=version, changed=False, report=report)
    return dict(version=draft(p, s, "演奏润色"), changed=True, report=report)


@app.tool(annotations=create)
async def finish_take(
    version: str, strength: float = 0.85, voice_track: int | None = None
) -> dict:
    """Export a separate performance and mix review. 按原谱完成演奏与混音检查，生成独立 DAWproject、试听、MIDI 和带验收数据的源谱。保留原音高、起拍、配器和录音。实际渲染可能需要几分钟。结果含需复听的提示。"""
    import finish

    p, s = get(version)

    def render():
        with RENDER_LOCK:
            return finish.run(p, s, ROOT, checked_audio, strength, voice_track)

    return await asyncio.to_thread(render)


@app.tool(annotations=create)
def shape_lead(version: str, track: int) -> dict:
    """Shape lead articulation using an external guitar bank. 使用实录电吉他处理单音主奏。保留音符、休止与拍点。轨号从 1 开始。已处理则不生成副本。"""
    import lead

    p, s = get(version)
    t = wb.resolve_ids(s, [track])[0]
    r = lead.enable(t)
    if r["changed"]:
        s.get("finish_pass", {}).pop("checks", None)
        version = draft(p, s, "主音演奏")
    return dict(version=version, **r)


@app.tool(annotations=read)
async def section_balance(version: str, voice_track: int, seconds: int = 16) -> dict:
    """Compare vocal and accompaniment levels by section. 按段实测人声减整组伴奏的电平差、靠前乐器和可接句的空隙。轨号从 1 开始。数值不是响度目标。"""
    p, s = get(version)

    def run():
        with RENDER_LOCK, tempfile.TemporaryDirectory(dir=p.parent) as t:
            return foreground.report(
                s, material(p, s, Path(t) / "printed"), voice_track, seconds
            )

    return await asyncio.to_thread(run)


@app.tool(annotations=create)
def spotlight_phrases(version: str, cues: list[foreground.Cue]) -> dict:
    """Rewrite foreground level curves on selected parts. 为指定的伴奏轨重写前景音量线。每条用 tracks 轨号列表、start 与 end 秒、db 增减量和 fade 渐变秒数。保留其他控制线与音符。"""
    p, s = get(version)
    edited = foreground.apply(s, cues)
    if edited:
        s.get("finish_pass", {}).pop("checks", None)
        version = draft(p, s, "伴奏层次")
    return dict(version=version, tracks=edited)


@app.tool(annotations=create)
async def compare_lead_roles(
    version: str,
    track: int,
    start: float,
    seconds: float = 16,
    anchors: list[tuple[float, float, int, int]] | None = None,
) -> dict:
    """Compare original, restrained and muted guitar leads. 同一段伴奏等响对比原主音、克制演奏、撤下主音。可选 anchors 为原起点秒、时长秒、原 MIDI 音高、力度。输出单个试听文件，不修改工程。"""
    import lead_roles, lead, continuity as c, studio, numpy as np

    p, s = get(version)
    if not (0 <= start and 3 <= seconds <= 45 and start + seconds <= s["duration"]):
        raise ValueError("Choose 3–45 seconds within this score")
    t = copy.deepcopy(wb.resolve_ids(s, [track])[0])
    lead.enable(t)
    t.update(muted=False, take_seed=t.get("take_seed", track - 1))
    original = t.pop("answer_notes", None)
    answer = anchors if anchors is not None else original or lead_roles.simplify(t)
    lead_roles.part(t, answer)

    def run():
        with (
            RENDER_LOCK,
            tempfile.TemporaryDirectory(dir=p.parent, prefix=".roles-") as td,
        ):
            tmp = Path(td)
            folder = material(p, s, tmp / "all")
            a = round(start * c.S)
            b = round((start + seconds) * c.S)
            ground = np.zeros((b - a, 2), "f")
            for i, f in enumerate(c.printed(s, folder), 1):
                if i != track:
                    ground += c.read_mix(s, f, a, b)

            def solo(row, label):
                dst = tmp / label
                dst.mkdir()
                single = dict(s, tracks=[row], max_gain=1.0)
                single.pop("transitions", None)
                rep = studio.render(p, dst, single)
                wav = c.printed(single, dst / "stems")[0]
                return c.read_mix(single, wav, a, b) / rep["gain"]

            reference = c.read_mix(
                s, c.printed(s, folder)[track - 1], a, b, include_muted=True
            )
            old = solo(t, "original")
            if original:
                base = solo(dict(t, answer_notes=original), "current")
            else:
                base = old
            if np.max(abs(base)) < 1e-5 or np.max(abs(reference)) < 1e-5:
                raise ValueError(
                    "Choose an excerpt where the printed and scored soloist both play"
                )
            scale = float(np.linalg.norm(reference) / np.linalg.norm(base))
            old = old * scale if original else reference
            if np.max(abs(old)) < 1e-5:
                raise ValueError("Choose an excerpt with lead guitar")
            alt = solo(dict(t, answer_notes=answer), "answer") * scale
            out = tmp / "roles.m4a"
            result = lead_roles.compare(ground, old, alt, out)
            dst = p.parent / ("主音对比 " + tmp.name[-6:] + ".m4a")
            if dst.exists():
                raise FileExistsError(dst)
            out.rename(dst)
            return dict(result, path=str(dst), anchors=answer, start=start)

    return await asyncio.to_thread(run)


@app.tool(annotations=create)
def set_lead_role(
    version: str,
    track: int,
    role: Literal["original", "restrained", "off"],
    anchors: list[tuple[float, float, int, int]] | None = None,
) -> dict:
    """Create a reversible lead-role draft. 按试听选择建立可逆草稿。off 仅静音，original 恢复原谱，restrained 使用试听锚点。"""
    import lead_roles, lead

    p, s = get(version)
    t = wb.resolve_ids(s, [track])[0]
    if role != "restrained" and anchors is not None:
        raise ValueError("Anchors only apply to restrained")
    before = copy.deepcopy(t)
    lead.enable(t)
    t["muted"] = role == "off"
    if role == "restrained":
        answer = (
            anchors
            if anchors is not None
            else t.get("answer_notes") or lead_roles.simplify(t)
        )
        lead_roles.part(t, answer)
        t["answer_notes"] = [list(e) for e in answer]
    elif role == "original":
        t.pop("answer_notes", None)
    if t != before:
        s.get("finish_pass", {}).pop("checks", None)
        version = draft(p, s, "主音选择")
    return dict(version=version, role=role, track=track, changed=t != before)


@app.tool(annotations=create)
def set_space_cues(
    version: str,
    track: int,
    cues: list[
        tuple[
            Literal["glass", "breath", "reverse"],
            float,
            float,
            int,
            float,
            float,
            float,
        ]
    ],
) -> dict:
    """Change space cues on a score draft. 在已有配乐轨可逆重写空间音效。依次为类型、秒、长度、MIDI、峰值 dB、声像、末端漂移音分。reverse 用落键时间，漂移填零。传空列表撤回。"""
    import space_cues

    p, s = get(version)
    t = wb.resolve_ids(s, [track])[0]
    if t.get("muted") or "audio" in t:
        raise ValueError("Choose an active instrumental part")
    rows = [list(q) for q in cues]
    space_cues.validate(rows, s["duration"])
    if rows != t.get("space_cues", []):
        if rows:
            t["space_cues"] = rows
        else:
            t.pop("space_cues", None)
        s.get("finish_pass", {}).pop("checks", None)
        version = draft(p, s, "空间音效")
    return dict(version=version, track=track, count=len(rows))


@app.tool(annotations=create)
def mute_electric_guitars(version: str) -> dict:
    """Mute electric guitars in a draft. 检查电吉他音色、音箱和中文轨名，静音全部电吉他。保留其他声部、原谱和已有静音。返回新草稿或未变更的当前版本。"""
    import studio

    p, s = get(version)
    changed = []
    for i, t in enumerate(s["tracks"], 1):
        if (
            t.get("amp") in ("lead", "glass", "crunch")
            or t["name"].startswith("电吉他")
            or t.get("instrument") in studio.GUITARS
            or any(len(n) > 4 and n[4] in studio.GUITARS for n in t.get("notes", []))
        ) and not t.get("muted"):
            t["muted"] = True
            changed.append(i)
    if changed:
        s.get("finish_pass", {}).pop("checks", None)
        version = draft(p, s, "电吉他静音")
    return dict(version=version, changed=changed)


@app.tool(annotations=create)
def write_ribbon_solo(
    version: str,
    name: str,
    notes: list[tuple[float, float, int, int]],
    db: float = -25.0,
    colour: Literal["reed", "air", "slide"] = "reed",
) -> dict:
    """Write a continuous-pitch lead. 新建电子独奏，默认 reed 大跳交接、近音连奏。air 更轻，slide 仅用于刻意连续滑音。每音传起点秒、时长秒、MIDI 音高、力度。首尾相连为连奏，留空即换气。生成 CC11 和弯音。"""
    import ondes, studio

    p, s = get(version)
    if (
        not 1 <= len(notes) <= 1500
        or not -42 <= db <= -16
        or any(b + d > s["duration"] for b, d, _, _ in notes)
    ):
        raise ValueError("Check note count, gain and duration")
    t = dict(
        name=studio.safe(name),
        midi_name=name,
        instrument="ondes",
        notes=[list(e) for e in sorted(notes)],
        db=db,
        room=0,
    )
    s["tracks"].append(t)
    if colour == "slide":
        ondes.controls(t)
    else:
        import synth_touch

        synth_touch.shape(s, len(s["tracks"]), 0, s["duration"], colour)
    s.get("finish_pass", {}).pop("checks", None)
    return dict(
        version=draft(p, s, "电子独奏"), track=len(s["tracks"]), events=len(notes)
    )


@app.tool(annotations=create)
def perform_synth(
    version: str,
    track: int,
    start: float,
    end: float,
    colour: Literal["reed", "air"] = "reed",
) -> dict:
    """Shape synth performance across notes. 修整电子独奏。选择完整乐句的起止秒，reed 主奏或 air 气声。近音连奏，大跳交叉淡化，保留休止。glass 须整轨转换。输出带 CC11、弯音和分句的可撤回草稿。"""
    import synth_touch

    p, s = get(version)
    result = synth_touch.shape(s, track, start, end, colour)
    return dict(version=draft(p, s, "电子演奏"), track=track, **result)


@app.tool(annotations=read)
def inspect_synth(version: str, track: int, start: float, end: float) -> dict:
    """Inspect the sounding synth phrase. 按已保存的 RPP 分轨位置与推子测量连音处 30ms 相对前后 240ms 的电平，区分大跳、近音、换句。最多 45 秒。只提示复听，不能判定好听。"""
    import continuity as c, numpy as np, synth_touch

    p, s = get(version)
    project = project_for(p)
    if (
        not project
        or not 0 <= start < end <= s["duration"]
        or end - start > 45
        or not 1 <= track <= len(s["tracks"])
    ):
        raise ValueError("Choose a saved REAPER project, part and 0–45 second passage")
    tr = s["tracks"][track - 1]
    if (
        tr.get("instrument") != "ondes"
        and tr.get("voice_design", {}).get("tone") != "glass"
    ):
        raise ValueError("Select a mono ribbon or glass voice")
    f = c.printed(s, project)[track - 1]
    if f.muted or not f.gain:
        raise ValueError("Select an audible synth")
    notes = sorted(tr["notes"])
    rows = []
    for l, r in zip(notes, notes[1:]):
        a = r[0]
        if not start <= a < end:
            continue
        gap = a - l[0] - l[1]
        row = dict(
            second=round(a, 5), gap_ms=round(gap * 1000, 2), semitones=r[2] - l[2]
        )
        if gap > 1 / c.S:
            row.update(action="rest")
        else:
            choice = synth_touch.mode(tr, [r])
            row.update(
                action=("overlap" if abs(r[2] - l[2]) > 2 else "step")
                if choice
                else "legacy"
            )
            if 0.12 <= a <= s["duration"] - 0.12:
                t = round(a * c.S)
                win = round(c.S * 0.12)
                k = round(c.S * 0.015)
                x = c.read_mix(s, f, t - win, t + win)
                u = float(np.mean(x * x))
                row["relative_db"] = (
                    round(
                        float(
                            10
                            * np.log10(
                                (np.mean(x[win - k : win + k] ** 2) + 1e-14)
                                / (u + 1e-14)
                            )
                        ),
                        2,
                    )
                    if u > 1e-10
                    else None
                )
        rows.append(row)
    return dict(
        source="saved RPP, pre master",
        track=track,
        transitions=rows[:160],
        total=len(rows),
    )


@app.tool(annotations=read)
def find_splice_sounds(
    query: str = "",
    seconds: float = 1.0,
    brightness: Literal["dark", "any", "bright"] = "any",
    limit: int = 8,
) -> dict:
    """Rank locally synced WAV one-shots. 将 sample 和 sha256 传给 write_timbre_scene 的 sample 和 expected_sha256，需核实授权和根音。"""
    import splice_bank

    return splice_bank.search(query, seconds, brightness, limit)


@app.tool(annotations=read)
def find_scene_sounds(query: str = "", limit: int = 12) -> dict:
    """Search the workspace WAV collection. 查ARRANGER_HOME/samples中的本地短 WAV。按文件名关键词筛选，返回时长、频谱重心和校验值。无云端检索。"""
    return sound_scene.inventory(query, limit)


@app.tool(annotations=create)
def write_timbre_scene(
    version: str,
    layers: list[sound_scene.Layer],
    moves: list[sound_scene.Move],
) -> dict:
    """Add timbre layers or local tone moves. Layer notes use seconds, pitch and velocity. 新增可撤销的独立音色轨和局部明暗、强弱。layers 选 bell、analog、vocoder、sample、glass 或 drift。drift 让和声随拍点改变亮度，不切断音量。glass 用单音连奏让玻璃击音渐变成带颤音的持续音，音尾接住下音，留空时重新起音，单句最多 32 秒。notes 每行填起始秒、持续秒、MIDI 音高、力度。db 为活跃电平目标。vocoder 的 source 用既有轨号，lookahead 正秒数让包络预先出现。sample 需要本地短 WAV 和根音 root。moves 给乐器轨号与 points，每点填秒、相对 dB、暗化比例 0–1，首尾恢复 0 dB 和 0 暗化。两列表可分别为空。"""
    p, s = get(version)
    result = sound_scene.add(s, layers, moves)
    return dict(version=draft(p, s, "音色编排"), **result)


@app.tool(annotations=create)
async def export_reaper(version: str) -> dict:
    """Export a new REAPER session, MIDI, score and listening copy. 从固定速度源谱新建独立 REAPER 分轨音频工程和 MIDI、M4A、源谱。首版新编曲一，后续依次用新编曲一 V1、新编曲一 V2。不会保存或覆盖已打开的标签页。"""
    import reaper_export, studio

    p, s = get(version)
    wb.check(s)
    for tr in s["tracks"]:
        if "audio" in tr:
            checked_audio(p, tr)

    def run():
        with (
            RENDER_LOCK,
            tempfile.TemporaryDirectory(dir=p.parent.parent, prefix=".rpp-") as tmp,
        ):
            title = reaper_export.numbered(p.parent.parent)
            target = p.parent.parent / title
            s["title"] = title
            render = Path(tmp) / "print"
            render.mkdir()
            studio.render(p, render, s)
            out = Path(tmp) / title
            out.mkdir()
            result = reaper_export.package(p, s, render, out)
            import score_session as ss, reaper_media

            data, rows = ss.sequence(s)
            (out / (title + ".mid")).write_bytes(data)
            ss.write(out, s, reaper_media.tracks(s, out / (title + ".RPP")), rows)
            result.update(session=str(target / "制作/制作.RPP"), midi_tracks=list(rows))
            if target.exists() or target.is_symlink():
                raise FileExistsError(target)
            out.rename(target)
            return dict(
                result,
                path=str(target / (title + ".RPP")),
                version=str((target / (title + " 源谱.json")).relative_to(ROOT)),
            )

    return await asyncio.to_thread(run)


@app.tool(annotations=read)
def inspect_reaper(version: str) -> dict:
    """Inspect the matching active REAPER project. 只读检查当前打开的 REAPER 工程，返回轨道、推子、静音、独奏、音频素材缺失和游标。items_at_cursor 仅表示媒体覆盖，不能证明该处有声音。"""
    import reaper_live

    p, s = get(version)
    return reaper_live.inspect(p, s)


@app.tool(annotations=create)
def cue_reaper(version: str, second: float) -> dict:
    """Move the stopped matching REAPER cursor in seconds. 仅在匹配的 REAPER 工程停止时移动编辑光标并回读秒数。不会启动播放、录制或保存。"""
    import reaper_live

    p, s = get(version)
    result = reaper_live.inspect(p, s, second)
    return dict(
        second=result["cursor"], play_state=result["play_state"], dirty=result["dirty"]
    )


def saved_project(p):
    project = project_for(p)
    if not project:
        raise ValueError(
            "Use export_reaper first. A saved fixed-tempo audio project is required."
        )
    return project


@app.tool(annotations=read)
def read_phrase(version: str, track: int, start: float, end: float) -> dict:
    """Read phrase notes, rests and timing. 按秒读取一轨音符、力度、音长、音量线和源谱指纹。一次最多 32 秒，轨号从 1 起。"""
    _, s = get(version)
    return pc.phrase(s, track, start, end)


@app.tool(annotations=read)
def diagnose_passage(version: str, second: float, radius: float = 3) -> dict:
    """Trace sudden dullness or simultaneous drops. 找突然发闷的位置和同时衰减的乐器。仅分析已保存的分轨，候选点需要回听。"""
    import reaper_media

    p, s = get(version)
    return pc.trace(s, reaper_media.tracks(s, saved_project(p)), second, radius)


@app.tool(annotations=read, structured_output=False)
def hear_passage(
    version: str,
    start: float,
    end: float,
    tracks: list[int] | None = None,
    entrance: pc.Entrance | None = None,
    solo: lead_arc.Solo | None = None,
    order: Literal["AB", "BA", "AA", "BB"] = "AB",
):
    """Compare an edit against the current phrase. 等响比较可选 solo 主奏草案的局部或 entrance 清音渐入的同一窗口，不写文件。默认返回最多 12 秒的本地 WAV 音频给支持音频的客户端。默认全曲混合，可选轨号。5.18 混音下的吉他沿用总线和音量线。无上传或自动播放。"""
    import base64, phrase_studio, reaper_media
    from mcp.types import AudioContent

    p, s = get(version)
    if (solo or entrance) and s.get("mixdesk"):
        import ear, mix_session as ms, mixdesk

        request = solo or entrance
        if (solo and entrance) or (tracks and request.support not in tracks):
            raise ValueError("Include the edited part and compare one phrase at a time")
        if not request.start <= start < end <= request.end or (
            entrance and (start, end) != (entrance.start, entrance.end)
        ):
            raise ValueError(
                "Choose a passage within the solo or the exact clean entrance"
            )
        pc.span(s, start, end, 12)
        with RENDER_LOCK:
            plan = mixdesk.MixPlan.model_validate(s["mixdesk"]["plan"])
            session = ms.prepare(p, s, saved_project(p), plan, insert=request)
            x, y = ms.audition(session, start, end, tracks)
        return ear.wav(ear.pair(x, y, order)[0])
    if solo is not None:
        import ear

        if (
            entrance
            or not solo.start <= start < end <= solo.end
            or (tracks and solo.support not in tracks)
        ):
            raise ValueError("Audition the lead within the proposed solo only")
        files = reaper_media.tracks(s, saved_project(p))
        for j in tracks or []:
            pc.part(s, j)
        a, b = pc.span(s, start, end, 12)
        _, response, _ = lead_arc.preview(s, files, solo)
        offset = a - round(solo.start * reaper_media.S)
        x = pc.mix(files, a, b, tracks or None)
        y = (
            x
            - reaper_media.read(files[solo.support - 1], a, b)
            + response[offset : offset + b - a]
        )
        return ear.wav(ear.pair(x, y, order)[0])
    if entrance is not None:
        import guitar_entry, ear

        if (start, end) != (entrance.start, entrance.end) or (
            tracks is not None and entrance.support not in tracks
        ):
            raise ValueError("Include the response and match the entrance window")
        files = reaper_media.tracks(s, saved_project(p))
        for j in tracks or []:
            pc.part(s, j)
        a, b = pc.span(s, start, end, 12)
        _, response, _ = guitar_entry.preview(s, files, entrance)
        x = pc.mix(files, a, b, tracks or None)
        y = x - reaper_media.read(files[entrance.support - 1], a, b) + response
        return ear.wav(ear.pair(x, y, order)[0])
    if order != "AB":
        raise ValueError("Order requires a paired audition")
    wav = phrase_studio.audition(
        s, reaper_media.tracks(s, saved_project(p)), start, end, tracks or []
    )
    return [
        AudioContent(
            type="audio", mimeType="audio/wav", data=base64.b64encode(wav).decode()
        )
    ]


@app.tool(annotations=create)
def make_midi_session(version: str) -> dict:
    """Add a production session with MIDI guides. 给已有的平速分轨工程新建制作/制作.RPP。保留原声，静音 MIDI 供钢琴卷帘修改。不会覆盖。"""
    import score_session as ss, reaper_media

    with RENDER_LOCK:
        p, s = get(version)
        files = reaper_media.tracks(s, saved_project(p))
        _, rows = ss.sequence(s)
        with tempfile.TemporaryDirectory(dir=p.parent) as tmp:
            ss.write(Path(tmp), s, files, rows)
            target = p.parent / "制作"
            if target.exists() or target.is_symlink():
                raise FileExistsError(target)
            (Path(tmp) / "制作").rename(target)
        return dict(path=str(target / "制作.RPP"), midi_tracks=list(rows))


@app.tool(annotations=read)
def session_note_changes(version: str, track: int, start: float, end: float) -> dict:
    """Read note edits from the production session. 读取制作.RPP 中一轨已有音符的修改。只生成提案，确认范围后才交给 revise_phrase。"""
    import score_session as ss

    p, s = get(version)
    return ss.diff(p.parent / "制作/制作.RPP", s, track, start, end)


@app.tool(annotations=create)
async def revise_phrase(
    version: str,
    track: int,
    start: float,
    end: float,
    snapshot: str,
    intent: str,
    edits: list[pc.NoteEdit] | None = None,
    rides: list[pc.Ride] | None = None,
) -> dict:
    """Save a phrase revision separately. 独立生成修改版。用 read_phrase 指纹和音符编号改一轨，可附多轨 [秒,相对dB] 曲线，两端归零。REAPER 离线渲染前后对照，保护段外和原版。"""
    import phrase_studio

    def run():
        with RENDER_LOCK:
            p, s = get(version)
            for t in s["tracks"]:
                if "audio" in t:
                    checked_audio(p, t)
            return phrase_studio.branch(
                ROOT,
                version,
                p,
                s,
                saved_project(p),
                track,
                start,
                end,
                snapshot,
                edits or [],
                rides or [],
                intent,
            )

    return await asyncio.to_thread(run)


@app.tool(annotations=read, structured_output=False)
def ear_probe(sequence: str, held: int):
    """Run a six-tone listening check. 经实际听审通路发送六个高低音。用客户端 --blind 隐藏答案，校验音高与长音位置。"""
    import ear

    return ear.wav(ear.probe(sequence, held))


@app.tool(annotations=read)
def find_answer_spaces(version: str, voice_track: int, seconds: float = 2.5) -> dict:
    """Find instrumental response windows in vocal gaps. 用实印人声定位可回应的间隙，列出每处现有的突出乐器。保留呼吸和有意的静默。"""
    import reaper_media, ear

    p, s = get(version)
    return dict(
        snapshot=pc.digest(s),
        **ear.gaps(s, reaper_media.tracks(s, saved_project(p)), voice_track, seconds),
    )


@app.tool(annotations=read)
def audit_melody(
    version: str, track: int, start: float, end: float, voice_track: int | None = None
) -> dict:
    """Compare melodic evidence with an external Basic Pitch model. Basic Pitch 分别听独奏、全混音、撤去独奏的同段音频，核对实际音高与音长重合。不能代替记忆测试。"""
    import reaper_media as media, ear

    p, s = get(version)
    lo, hi = pc.span(s, start, end, 12)
    t = pc.part(s, track)
    files = media.tracks(s, saved_project(p))
    if voice_track is not None:
        pc.part(s, voice_track)
    notes = [
        n for n in t.get("notes", []) if start <= n[0] and n[0] + n[1] <= end + 1e-6
    ]
    return dict(
        pitches=[n[2] for n in notes],
        **ear.check(
            pc.mix(files, lo, hi),
            media.read(files[track - 1], lo, hi),
            media.read(files[voice_track - 1], lo, hi)
            if voice_track is not None
            else None,
            notes,
            start,
        ),
    )


@app.tool(annotations=read, structured_output=False)
def hear_comparison(
    before: str,
    after: str,
    start: float,
    end: float,
    order: Literal["AB", "BA", "AA", "BB"] = "AB",
    match: bool = True,
):
    """Hear the same window across two versions. 将同一首歌两个版本的同窗混音按指定顺序返回 WAV。用客户端隐藏顺序。对照 AA/BB，默认按 EBU R128 等响。"""
    import reaper_media as media, ear

    a, s = get(before)
    b, t = get(after)
    if (
        a.parent.parent != b.parent.parent
        or s["bpm"] != t["bpm"]
        or s["duration"] != t["duration"]
    ):
        raise ValueError("Choose two aligned versions of this song")
    lo, hi = pc.span(s, start, end, 12)
    x, y = [
        pc.mix(media.tracks(score, saved_project(p)), lo, hi)
        for score, p in [(s, a), (t, b)]
    ]
    return ear.wav(ear.pair(x, y, order, match)[0])


@app.tool(annotations=read, structured_output=False)
def hear_refrain(
    version: str,
    plan: refrain.Plan,
    start: float,
    end: float,
    order: Literal["AB", "BA", "AA", "BB"] = "AB",
):
    """Audition an instrumental reply. 在内存试编器乐回应，按等响同窗试听原版与提案。每段 1–12 秒，顺序可颠倒，未写文件。"""
    import reaper_media as media, ear

    with RENDER_LOCK:
        p, s = get(version)
        x, y = refrain.preview(
            p, s, media.tracks(s, saved_project(p)), plan, start, end
        )
        return ear.wav(ear.pair(x, y, order)[0])


@app.tool(annotations=create)
async def write_refrain(version: str, plan: refrain.Plan) -> dict:
    """Write the auditioned reply to a new version. 把已试听的动机写入新版本。at/durations 单位秒，pitches/pressure 为 MIDI 音高与力度。保护原唱，校验 REAPER 两次渲染。"""

    def run():
        with RENDER_LOCK:
            p, s = get(version)
            return refrain.publish(ROOT, version, p, s, saved_project(p), plan)

    return await asyncio.to_thread(run)


@app.tool(annotations=read, structured_output=False)
def hear_string_line(
    version: str,
    plan: string_line.GuitarPlan,
    start: float,
    end: float,
    order: Literal["AB", "BA", "AA", "BB"] = "AB",
    solo: bool = False,
):
    """Audition a recorded guitar string line with external assets. 等响比较原版和按弦演奏的电吉他方案。solo 仅听新版吉他，默认听整段混音。"""
    import reaper_media as media, ear

    with RENDER_LOCK:
        p, s = get(version)
        files = media.tracks(s, saved_project(p))
        if solo:
            lo, hi = pc.span(s, start, end, 12)
            y = string_line.layer(p, s, plan)[-1][lo:hi]
            return ear.wav(y)
        x, y = refrain.preview(p, s, files, plan, start, end)
        return ear.wav(ear.pair(x, y, order)[0])


@app.tool(annotations=create)
async def restore_string_line(version: str, plan: string_line.GuitarPlan) -> dict:
    """Restore a muted guitar line to a new version. 在独立版本中恢复一条静音主奏吉他。revise_grouped 可重写已分组的主奏，提供所有原句及修订，勿重复添加已有推子。按拨弦分组，第 1 弦 是高音 E。保留其他静音和原唱。"""

    def run():
        with RENDER_LOCK:
            p, s = get(version)
            return refrain.publish(ROOT, version, p, s, saved_project(p), plan)

    return await asyncio.to_thread(run)


@app.tool(annotations=read)
async def verify_performance(version: str, voice_track: int, guitar_track: int) -> dict:
    """Review vocal balance, drum accents and string phrasing. 检查人声与伴奏、电平、鼓与镲、弦乐表情、吉他连奏与句尾、鼓组混音。返回已证实比例，保留两项听感。仅支持本工具的固定速度分轨。"""
    import performance_review

    def run():
        with RENDER_LOCK:
            p, s = get(version)
            return performance_review.audit(
                p, s, saved_project(p), voice_track, guitar_track
            )

    return await asyncio.to_thread(run)


@app.tool(annotations=read)
def forecast_resonance(
    kind: Literal["guitar", "arco", "pizz", "piano"],
    early_db: float | None = None,
    midi: int | None = None,
) -> dict:
    """Estimate a level trajectory for diagnosis. 预测相对电平，仅做诊断。early_db 为 166 毫秒与 70 毫秒两个 64 毫秒窗口的 RMS 分贝差。干电吉他可只给 MIDI 音高。拉弓用 arco，拨奏用 pizz。"""
    import resonance

    return resonance.inspect(kind, early_db, midi)


@app.tool(annotations=read)
def listener_checkpoints(
    version: str,
    focus: list[int],
    voice: int | None = None,
    seconds: list[float] | None = None,
) -> dict:
    """Select short listening checkpoints around transitions. 按段落或自选时间取前四秒和后六秒，比较目标、人声、混音、去掉目标的电平。只为试听定位，不能推断受欢迎程度。"""
    import listening_lab, reaper_media

    p, s = get(version)
    return listening_lab.checkpoints(
        s, reaper_media.tracks(s, saved_project(p)), focus, voice, seconds
    )


@app.tool(annotations=read, structured_output=False)
def hear_role(
    version: str,
    focus: list[int],
    start: float,
    end: float,
    mode: Literal["mix", "without", "solo"] = "mix",
):
    """Hear the mix, an isolated part or the mix without it. 复核伴奏辨识度，先无人为提示地听原混音，再听撤掉目标、目标独奏。保持三者同一增益。最多 12 秒。"""
    import listening_lab, reaper_media, ear

    p, s = get(version)
    return ear.wav(
        listening_lab.audition(
            s, reaper_media.tracks(s, saved_project(p)), focus, start, end, mode
        )
    )


@app.tool(annotations=read)
def guitar_envelope(
    early_db: float,
    midi: int | None = None,
    references: list[list[float]] | None = None,
    matching_touch: bool = False,
    heard_db: list[float] | None = None,
    observed_db: list[float] | None = None,
    string: int | None = None,
) -> dict:
    """Estimate the decay of a dry guitar note. 干吉他单拨。各 64ms 窗相对 70ms 的 dB，early_db 在 166ms。string 为 1 至 6，高音 E 为 1。设置弦号时 references 每行为 [弦号,MIDI,166,300,500,700]，不设弦号仍传 [MIDI,166,300,500,700]，仅同琴同力度同录音链且 matching_touch 才用。heard_db 依次提供已知的 300、500ms 读数来更新未来。或单独给 observed_db 三个实测值复核早期预测。"""
    import resonance

    if string is not None and not 1 <= string <= 6:
        raise ValueError("Use string 1 through 6")
    refs = references if matching_touch else None
    if refs is not None and midi is None:
        raise ValueError("Give a pitch for reference calibration")
    if observed_db is not None:
        if heard_db:
            raise ValueError("Do not score windows already used for updating")
        return resonance.assess_guitar_tail(early_db, observed_db, midi, refs, string)
    return resonance.follow_guitar(early_db, midi, refs, heard_db or [], string)


@app.tool(annotations=read)
def project_next_window(history_db: list[float]) -> dict:
    """Forecast a following window from three observations. 连续单拨干声，按时间给三个相邻不重叠 64ms 窗的 RMS 分贝。只推下一窗。突变时返回 keep_recording。"""
    import resonance

    return resonance.next_window(history_db)


@app.tool(annotations=read, structured_output=False)
def inspect_handoff(
    version: str, voice: int, at: float, detail: list[int] | None = None
) -> dict:
    """Check instrumental overlap with vocal entries and releases. 在指定秒检查歌词与乐器的交接。比较前后分轨、扫弦聚集和邻近短断口，供等响复听。不猜歌词或自动调音。"""
    import handoff, reaper_media

    p, s = get(version)
    return handoff.audit(s, reaper_media.tracks(s, saved_project(p)), voice, at, detail)


@app.tool(annotations=read, structured_output=False)
def inspect_rhythm_alignment(
    version: str, tracks: list[int], start: float = 0.0, end: float | None = None
) -> dict:
    """Measure attacks against score time on rendered audio. 检查实印分轨起音相对谱面的时间。忽略有前音干扰的片段，不自动移轨。"""
    import ensemble_timing, reaper_media

    p, s = get(version)
    return ensemble_timing.inspect(
        s,
        reaper_media.tracks(s, saved_project(p)),
        tracks,
        start,
        s["duration"] if end is None else end,
    )


@app.tool(annotations=read, structured_output=False)
def check_voicing(
    version: str, bass: int, start: float = 0.0, end: float | None = None
) -> dict:
    """Flag simultaneous major and minor thirds against the selected bass. 复核配器的大小三度冲突。bass 为有音符的贝斯轨号。按源谱和当前实印分轨电平筛查，默认全曲。不改音、不代表完整和弦识别。"""
    import voicing, reaper_media

    p, s = get(version)
    return voicing.scan(s, reaper_media.tracks(s, saved_project(p)), bass, start, end)


@app.tool(annotations=read)
def arrange_focus(
    version: str,
    lead: int,
    bed: list[int],
    voice: int,
    start: float,
    end: float,
    trim: float = 1.8,
) -> dict:
    """Review lead contour, rhythm and response timing. 观察主奏轮廓回归、鼓贝斯重音和回答句。指定原唱与可后退的伴奏声部。仅建议 1–12 秒内的混音改动，不写入。"""
    import listening_lab, reaper_media

    p, s = get(version)
    return listening_lab.focus_plan(
        s, reaper_media.tracks(s, saved_project(p)), lead, bed, voice, start, end, trim
    )


@app.tool(annotations=read, structured_output=False)
def hear_focus(
    version: str,
    lead: int,
    bed: list[int],
    voice: int,
    start: float,
    end: float,
    trim: float = 1.8,
    order: Literal["AB", "BA", "AA", "BB"] = "AB",
):
    """Hear a proposed change in focus. 等响试听 arrange_focus 的单一改动，A 原版 B 暂收伴奏，不保存。"""
    import listening_lab, reaper_media, ear

    p, s = get(version)
    return ear.wav(
        listening_lab.hear_focus(
            s,
            reaper_media.tracks(s, saved_project(p)),
            lead,
            bed,
            voice,
            start,
            end,
            trim,
            order,
        )
    )


@app.tool(annotations=read, structured_output=False)
def hear_guitar_model(
    version: str,
    tracks: list[int],
    start: float,
    end: float,
    context: bool = False,
    order: Literal["AB", "BA", "AA", "BB"] = "AB",
):
    """Compare supported recorded guitar models. 对 5.11 和 5.13 主奏比较已印收音与旧固定下滑。对有完整 5.9 参数的工程做 1–12 秒等响盲听。A 为实印，B 测试清音轮换、按谱收音和主奏平收。context 开启时包含原混音及人声。保留扫弦，不写文件。"""
    import reaper_media, guitar_lab, ear

    with RENDER_LOCK:
        p, s = get(version)
        files = reaper_media.tracks(s, saved_project(p))
        if s.get("revision", {}).get("plan", {}).get("engine") in (
            "guitar_take 5.11",
            "guitar_take 5.13",
        ):
            import guitar_print

            return ear.wav(
                guitar_print.compare(s, files, tracks, start, end, context, order)
            )
        return ear.wav(guitar_lab.compare(s, files, tracks, start, end, context, order))


@app.tool(annotations=create)
async def export_guitar_pair(version: str, plan: guitar_take.Take) -> dict:
    """Export a lead excerpt and a vocal-free ensemble using external recordings. 输出指定段落的主奏和无人声合奏，verify_decay 检查单拨长音，返回 dry_decay_check 时复核 review_at。可选与独奏同一段或全曲。按独立工程处理，不写入原谱。显式提供人声轨和吉他轨。可用 strums 在同段试听中安排上下扫、闷扫，另导出节奏扫弦，并返回主奏衰减统计。支持主奏拨弦衰减、实录箱体与回声量调节，自动保留已有试听。"""

    def run():
        with RENDER_LOCK:
            p, s = get(version)
            return guitar_take.export(p, s, saved_project(p), plan)

    return await asyncio.to_thread(run)


@app.tool(annotations=read)
def inspect_instrument_pass(
    version: str,
    start: float,
    end: float,
    tracks: list[int] | None = None,
    foreground: int | None = None,
) -> dict:
    """Review foreground overlap and instrumental roles. 检查最多 32 秒的乐器角色、近同时起音、实印电平和凹口。指定 foreground 主奏可查同音、八度和延音重叠。省略 tracks 时查全部有谱的旋律轨。仅提示，返回源谱指纹。"""
    import ensemble_session as es, reaper_media as rm

    p, s = get(version)
    files = rm.tracks(s, saved_project(p))
    result = es.inspect(s, files, tracks, start, end)
    if foreground is not None:
        result["unison_review"] = es.overlap_review(
            s, files, foreground, tracks, start, end
        )
    return result


@app.tool(annotations=read, structured_output=False)
def hear_ensemble_versions(
    before: str,
    after: str,
    start: float,
    end: float,
    tracks: list[int] | None = None,
    order: Literal["AB", "BA", "AA", "BB"] = "AB",
):
    """Compare printed stems between versions. 比较同一歌曲两版 1–12 秒实印音频。可指定乐器组，默认全曲混音。两段等响。"""
    import ensemble_session as es, reaper_media as rm, ear

    p, s = get(before)
    q, t = get(after)
    if p.parent.parent != q.parent.parent:
        raise ValueError("Use two versions of one song")
    return ear.wav(
        es.printed_pair(
            s,
            rm.tracks(s, saved_project(p)),
            t,
            rm.tracks(t, saved_project(q)),
            tracks,
            start,
            end,
            order,
        )
    )


@app.tool(annotations=create)
async def write_instrument_pass(
    version: str,
    snapshot: str,
    tracks: list[int],
    rides: list[pc.Ride] | None = None,
    entrance: pc.Entrance | None = None,
    solo: lead_arc.Solo | None = None,
) -> dict:
    """Save a separate ensemble revision. 在新编号 REAPER 工程中分乐器演奏。先 inspect_instrument_pass。局部可选 solo 主音吉他独奏替换或 entrance 清音吉他渐入，tracks 只选 support，不能叠加 rides。默认整轨一次，套鼓成组选，人声锁定。可传所选轨的临时退让曲线，首尾 0，中间 -9 到 0 dB。"""
    import ensemble_session as es

    def run():
        with RENDER_LOCK:
            p, s = get(version)
            curves = {r.track: r.points for r in rides or []}
            if len(curves) != len(rides or []):
                raise ValueError("Use one curve per part")
            if solo and entrance:
                raise ValueError("Use one insert at a time")
            if s.get("mixdesk") and (solo or entrance):
                import mix_session as ms, mixdesk

                request = solo or entrance
                if tracks != [request.support] or curves:
                    raise ValueError(
                        "Change a single supported insert under the saved mix"
                    )
                plan = mixdesk.MixPlan.model_validate(s["mixdesk"]["plan"])
                return ms.export(p, s, saved_project(p), plan, snapshot, insert=request)
            return es.render_branch(
                p,
                s,
                saved_project(p),
                version,
                tracks,
                curves,
                snapshot,
                entrance=solo or entrance,
            )

    return await asyncio.to_thread(run)


@app.tool(annotations=read)
def inspect_guitar_joins(version: str, track: int, start: float, end: float) -> dict:
    """Inspect string changes, re-picks and legato. 按演奏时刻区分跨弦重拨、同弦重拨、勾弦、击弦及滑音。最多 32 秒。只给候选，不自动改谱。"""
    import guitar_join, reaper_media as rm

    p, s = get(version)
    pc.span(s, start, end)
    part = pc.part(s, track)
    files = rm.tracks(s, saved_project(p))
    return dict(
        snapshot=pc.digest(s), **guitar_join.inspect(part, files[track - 1], start, end)
    )


@app.tool(annotations=read)
def inspect_band_overlap(
    version: str,
    focus: list[int],
    start: float,
    end: float,
    protect: list[int] | None = None,
) -> dict:
    """Find local upper-mid rises contributed by the focus part. 识别全混音中由焦点声部贡献的局部中高频突跳。返回试听建议，保留有意重音，避免重复应用。"""
    import band_overlap, reaper_media as rm

    p, s = get(version)
    return band_overlap.inspect(
        s, rm.tracks(s, saved_project(p)), focus, start, end, protect
    )


@app.tool(annotations=create)
async def write_guitar_joins(
    version: str,
    snapshot: str,
    rides: list[pc.Ride] | None = None,
    shift_reply_at: float | None = None,
) -> dict:
    """Write guitar junction changes for compatible recorded takes. 对已保存的 5.11/5.13 phrase 吉他整组做一次换音与扫弦调整，另存新版本。可选将指定乐句开头的大滑音与下行重拨试换成相邻弦勾弦，或给主音和清音各一条退让曲线。"""
    import ensemble_session as es

    def run():
        with RENDER_LOCK:
            p, s = get(version)
            selected = [
                i
                for i, u in enumerate(s["tracks"], 1)
                if u.get("instrument") in ("lead", "clean")
                and not u.get("muted")
                and u.get("strums")
            ]
            curves = {r.track: r.points for r in rides or []}
            if len(curves) != len(rides or []):
                raise ValueError("Use one curve per guitar")
            return es.render_branch(
                p,
                s,
                saved_project(p),
                version,
                selected,
                curves,
                snapshot,
                guitar=True,
                phrase=shift_reply_at,
            )

    return await asyncio.to_thread(run)


@app.tool(annotations=read)
def inspect_piano_touch(
    version: str, track: int, mode: piano_touch.Style = "voiced"
) -> dict:
    """Inspect overlapping piano keys and proposed changes. 统计钢琴谱面同键重叠及修订范围，按同键松手、和弦聚拢、旋律分层和精简四种方式预查。分解和弦可用 pedal 方案查相邻音延留。"""
    _, s = get(version)
    part = pc.part(s, track)
    if part.get("key_balance"):
        return {
            "snapshot": pc.digest(s),
            "applied": part["key_balance"],
            "after": piano_touch.audit(part["notes"]),
        }
    _, report = piano_touch.revise(s, track, mode)
    return {"snapshot": pc.digest(s), **report}


@app.tool(annotations=read, structured_output=False)
async def hear_piano_touch(
    version: str,
    track: int,
    start: float,
    end: float,
    mode: piano_touch.Style = "voiced",
    solo: bool = False,
    first_mix: dict | None = None,
    order: Literal["AB", "BA", "AA", "BB"] = "AB",
):
    """Compare piano articulation at matched levels. 等响试听当前版与钢琴修订，取 1–12 秒。release 松键，compact 收紧和弦，voiced 加入声部分层，spare 可减去重复的落音。pedal 按真实踏板处理。无混音台的旧工程传 first_mix。"""
    import mix_session as ms, mixdesk, ear

    def run():
        with RENDER_LOCK:
            p, s = get(version)
            pc.span(s, start, end, 12)
            saved = s.get("mixdesk", {}).get("plan")
            if (saved is None) == (first_mix is None):
                raise ValueError(
                    "Provide first_mix only for a legacy project without an editable mix"
                )
            plan = mixdesk.MixPlan.model_validate(
                saved if saved is not None else first_mix
            )
            stage = ms.prepare(p, s, saved_project(p), plan, piano=(track, mode))
            x, y = ms.audition(stage, start, end, [track] if solo else None)
            return ear.wav(ear.pair(x, y, order)[0])

    return await asyncio.to_thread(run)


@app.tool(annotations=create)
async def write_piano_touch(
    version: str,
    track: int,
    snapshot: str,
    mode: piano_touch.Style = "voiced",
    unnumbered: bool = False,
    first_mix: dict | None = None,
) -> dict:
    """Save a separate piano revision. 仅在确认制作时另存钢琴修订。明确要求不带版本号才用 unnumbered。拒绝覆盖现有文件。无混音台的旧工程传试听时的 first_mix。"""
    import mix_session as ms, mixdesk

    def run():
        with RENDER_LOCK:
            p, s = get(version)
            saved = s.get("mixdesk", {}).get("plan")
            if (saved is None) == (first_mix is None):
                raise ValueError(
                    "Provide first_mix only for a legacy project without an editable mix"
                )
            plan = mixdesk.MixPlan.model_validate(
                saved if saved is not None else first_mix
            )
            return ms.export(
                p,
                s,
                saved_project(p),
                plan,
                snapshot,
                piano=(track, mode),
                unnumbered=unnumbered,
            )

    return await asyncio.to_thread(run)


@app.tool(annotations=read)
def inspect_lead_choices(version: str, track: int) -> dict:
    """List lead alternatives for a mixed guitar insert. 读已混音的主奏插段，给出可保留的快句、过渡及源谱快照。时间为全曲秒数。"""
    _, s = get(version)
    return lead_trials.describe(s, track)


@app.tool(annotations=read, structured_output=False)
async def hear_lead_choice(
    version: str,
    track: int,
    mode: lead_trials.Choice,
    start: float,
    end: float,
    scope: lead_trials.Scope = "mix",
    order: Literal["AB", "BA", "AA", "BB"] = "AB",
):
    """Compare a supported lead choice with the mix. 等响比较当前和候选主奏，取插段内 1–12 秒。handoff 留快句并按重叠声部安排交接，quick 留快句，rest 撤主奏，touch 改指法，amp 改饱和，phrase 两者，classic 还原演奏。mix 听全曲，lead 听实印轨，di 听音箱前的指法。仅试听。"""
    import ear

    def run():
        with RENDER_LOCK:
            p, s = get(version)
            x, y = lead_trials.listen(
                p, s, saved_project(p), track, mode, scope, start, end
            )
            return ear.wav(ear.pair(x, y, order)[0])

    return await asyncio.to_thread(run)


@app.tool(annotations=create)
async def write_lead_choice(
    version: str, track: int, mode: lead_trials.Choice, snapshot: str
) -> dict:
    """Save a selected lead treatment separately. 用户确认制作后，按试听方案另存编号工程，校验源谱快照、两份 REAPER 工程、MIDI 和 AAC。"""
    import mix_session as ms

    def run():
        with RENDER_LOCK:
            p, s = get(version)
            plan, insert = lead_trials.proposal(s, track, mode)
            return ms.export(p, s, saved_project(p), plan, snapshot, insert=insert)

    return await asyncio.to_thread(run)


@app.tool(annotations=read)
def inspect_keyed_balance(
    version: str, key: int, start: float, end: float, exclude: list[int] | None = None
) -> dict:
    """Measure actual summed backing loss in a saved mix. key 为主唱，exclude 另列和声及人声效果轨，最长 12 秒。"""
    import mix_audit, mix_session, mixdesk

    p, s = get(version)
    if "mixdesk" not in s:
        raise ValueError("Requires a mixed project")
    with RENDER_LOCK:
        session = mix_session.prepare(
            p,
            s,
            saved_project(p),
            mixdesk.MixPlan.model_validate(s["mixdesk"]["plan"]),
            verify=True,
        )
        return mix_audit.keyed_balance(session, key, start, end, exclude or [])


@app.tool(annotations=read)
def inspect_mix_session(
    version: str, target: int, start: float, end: float, plan: bool = False
) -> dict:
    """Measure band overlap and get a mix snapshot for 0.2–15 seconds. 以 0.2–15 秒分频带复核主角与伴奏，逐轨静音反查，返回快照。plan=true 可读回保存的完整混音方案。"""
    import mix_audit, reaper_media as rm

    p, s = get(version)
    info = mix_audit.inspect(s, rm.tracks(s, saved_project(p)), target, start, end)
    desk = s.get("mixdesk", {})
    return dict(
        snapshot=pc.digest(s),
        engine=desk.get("engine"),
        plan=desk.get("plan") if plan else None,
        **info,
    )


@app.tool(annotations=read, structured_output=False)
async def hear_mix_session(
    version: str,
    start: float,
    end: float,
    plan: dict | None = None,
    order: Literal["AB", "BA", "AA", "BB"] = "AB",
    match: bool = True,
):
    """Audition a complete replacement mix plan over 1–12 seconds. 等响听 1–12 秒当前版和候选混音。无方案时对比制作工程的原始输入和当前实印。局部试听沿用已有母带保护，不重算全曲补偿。方案见混音专题。"""
    import mix_session as ms, mixdesk, ear

    def run():
        with RENDER_LOCK:
            p, s = get(version)
            project = saved_project(p)
            a, b = pc.span(s, start, end, 12)
            if plan is None:
                if not s.get("mixdesk"):
                    raise ValueError("Supply a candidate plan for an unmixed source")
                files, base, lanes, _ = ms.material(p, s, project)
                import numpy as np
                import reaper_media as rm

                x = np.zeros((b - a, 2), "f")
                for j, f in enumerate(base, 1):
                    y = rm.read(f, a, b)
                    if j in lanes:
                        y *= mixdesk.lane_gain(lanes[j], a, b)[:, None]
                    x += y
                y = pc.mix(files, a, b)
            else:
                stage = ms.prepare(p, s, project, mixdesk.MixPlan.model_validate(plan))
                x, y = ms.audition(stage, start, end)
            return ear.wav(ear.pair(x, y, order, match=match)[0])

    return await asyncio.to_thread(run)


@app.tool(annotations=create)
async def write_mix_session(version: str, snapshot: str, plan: dict) -> dict:
    """Write a new mix from a verified score snapshot and complete plan. 完整替换混音方案，另存编号工程。plan 包含 buses、master、可选 rides、linked_frets、reference_lufs、ceiling。复修从原底轨出发。验证主工程、可调总线、MIDI、AAC 后发布。"""
    import mix_session as ms, mixdesk

    def run():
        with RENDER_LOCK:
            p, s = get(version)
            return ms.export(
                p, s, saved_project(p), mixdesk.MixPlan.model_validate(plan), snapshot
            )

    return await asyncio.to_thread(run)


if __name__ == "__main__":
    app.run(transport="stdio")
