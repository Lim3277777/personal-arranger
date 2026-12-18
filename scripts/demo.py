"""Run an original four-bar sketch through a real stdio MCP client."""

import asyncio
import json
import os
from pathlib import Path
import sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def run():
    cmd = StdioServerParameters(
        command=sys.executable,
        args=["-I", "-B", "-X", "utf8", str(Path(__file__).resolve().with_name("music_mcp.py"))],
        env={k: v for k, v in os.environ.items() if k.startswith("ARRANGER_")},
    )
    async with stdio_client(cmd) as (inp, out), ClientSession(inp, out) as client:
        await client.initialize()

        async def call(name, **kwargs):
            r = await client.call_tool(name, kwargs)
            if r.isError:
                raise RuntimeError(r.content[0].text)
            return r.structuredContent or json.loads(r.content[0].text)

        take = await call(
            "new_project",
            title="Night Ferry",
            bpm=96,
            bars=4,
            parts=[
                dict(
                    instrument="ep",
                    notes=[
                        [1, 1, 1.5, 64, 76],
                        [1, 2.75, 0.5, 67, 60],
                        [1, 3.5, 1.25, 71, 88],
                        [2, 1, 2.3, 69, 73],
                        [2, 3.75, 0.5, 64, 58],
                        [3, 1, 1.75, 62, 68],
                        [3, 3, 0.75, 67, 81],
                        [3, 4, 0.75, 69, 60],
                        [4, 1, 2.8, 64, 66],
                    ],
                ),
                dict(
                    instrument="low",
                    notes=[
                        [i + 1, 1, 3.6, n, 72] for i, n in enumerate([36, 33, 38, 40])
                    ],
                    db=-27,
                ),
                dict(
                    instrument="kick",
                    notes=[
                        [i + 1, j, 0.25, 36, v]
                        for i in range(4)
                        for j, v in [(1, 94), (3.5, 69)]
                    ],
                    db=-26,
                ),
            ],
        )
        result = await call("export_reaper", version=take["version"])
        print(json.dumps(result, ensure_ascii=False, indent=2))
        # Independent expected kick times in a 96 BPM exercise, including a pickup.
        timing = dict(
            trim=0.1,
            drums=[dict(track=3, kind="kick", start=0, end=9.9, beat=0.625,
                        anchors=[0.1, 1.6625, 2.6, 4.1625, 5.1, 6.6625, 7.6, 9.1625])],
        )
        sync = await call("inspect_reference_sync", version=result["version"], timing=timing)
        assert sync["windows"][0]["on"] == 8, sync
        timing["drums"][0]["anchors"] = [v + 0.3125 for v in timing["drums"][0]["anchors"]]
        shifted = await call("inspect_reference_sync", version=result["version"], timing=timing)
        assert shifted["windows"][0]["state"] == "half_beat_early", shifted
        print("Timing: verified aligned and half-beat early controls")
        audit = await call(
            "inspect_mix_session", version=result["version"], target=1, start=0, end=8
        )
        assert audit["band_windows"]
        print("Audited", len(audit["band_windows"]), "overlapping bands")
        if "--mix" in sys.argv:
            mix = await call(
                "write_mix_session",
                version=result["version"],
                snapshot=audit["snapshot"],
                plan=dict(
                    buses=[
                        dict(name="Keys", parts=[1]),
                        dict(
                            name="Bass", parts=[2], key=1, fx=dict(dynamic=1.5, hz=230)
                        ),
                        dict(name="Beat", parts=[3]),
                    ]
                ),
            )
            print(mix["project"], mix["encoded"])
            version = str(
                next(Path(mix["project"]).parent.glob("*源谱.json")).relative_to(
                    Path(mix["project"]).parents[2]
                )
            )
            print(
                await call(
                    "inspect_keyed_balance", version=version, key=1, start=0, end=8
                )
            )
            check = await call("delivery_check", version=version, timing=timing)
            assert "Missing: timing" in check["blockers"] and check["timing"]["review"] == [1]
            assert not check["ready"] and "Missing: host" in check["blockers"]
            print("Review pending", check["blockers"])


if __name__ == "__main__":
    asyncio.run(run())
