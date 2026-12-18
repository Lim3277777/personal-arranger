"""Same stdio protocol for sessions that haven't loaded a newly installed tool."""

import asyncio, json, sys
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


async def main():
    cmd = StdioServerParameters(
        command=sys.executable,
        args=["-I", "-B", "-X", "utf8", str(Path(__file__).with_name("music_mcp.py").resolve())],
        env={
            k: v
            for k, v in __import__("os").environ.items()
            if k.startswith("PHRASEWEAVE_")
        },
    )
    async with stdio_client(cmd) as channels, ClientSession(*channels) as client:
        await client.initialize()
        if len(sys.argv) == 1:
            return [x.name for x in (await client.list_tools()).tools]
        args = sys.argv[2] if len(sys.argv) > 2 else "{}"
        data = json.load(sys.stdin) if args == "-" else json.loads(args)
        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object")
        hidden = None
        if sys.argv[3:] in (["--blind"], ["--blind-stream"]):
            import secrets

            if sys.argv[1] == "ear_probe":
                pattern = secrets.randbelow(62) + 1
                hidden = {
                    "sequence": format(pattern, "06b").translate(
                        str.maketrans("01", "LH")
                    ),
                    "held": secrets.randbelow(6) + 1,
                }
            elif (
                sys.argv[1] == "hear_passage"
                and (data.get("entrance") or data.get("solo"))
            ) or sys.argv[1] in (
                "hear_piano_touch",
                "hear_lead_choice",
                "hear_mix_session",
                "hear_ensemble_versions",
                "hear_focus",
                "hear_comparison",
                "hear_refrain",
                "hear_string_line",
                "hear_guitar_model",
            ):
                hidden = {"order": secrets.choice(("AB", "BA", "AB", "BA", "AA", "BB"))}
            else:
                raise ValueError("Choose a listening trial")
            data.update(hidden)
        out = await client.call_tool(sys.argv[1], data)
        if out.isError:
            raise ValueError(out.content[0].text)
        if out.content and out.content[0].type == "audio":
            import base64, io, wave

            wav = base64.b64decode(out.content[0].data, validate=True)
            with wave.open(io.BytesIO(wav)) as f:
                if hidden or sys.argv[3:] == ["--audio-base64"]:
                    if (
                        f.getsampwidth() != 2
                        or f.getnchannels() > 2
                        or f.getnframes() > f.getframerate() * 35
                    ):
                        raise ValueError("Use short PCM16 audio")
                    encoded = base64.b64encode(wav).decode("ascii")
                    if hidden:
                        return dict(answer=hidden, wav=encoded)
                    return encoded
                return dict(
                    format=out.content[0].mimeType,
                    bytes=len(wav),
                    rate=f.getframerate(),
                    seconds=f.getnframes() / f.getframerate(),
                )
        return out.structuredContent or json.loads(out.content[0].text)


if __name__ == "__main__":
    result = asyncio.run(main())
    if sys.argv[3:] == ["--blind-stream"]:
        # Avoid losing stereo, timing or the hidden order to a 1 MiB transport cap.
        import select

        payload = json.dumps(result, ensure_ascii=True, separators=(",", ":"))
        for i in range(0, len(payload), 480000):
            if i and (
                not select.select([sys.stdin], [], [], 25)[0]
                or not sys.stdin.readline()
            ):
                raise SystemExit(1)
            print(payload[i : i + 480000], flush=True)
    elif sys.argv[3:] == ["--audio-base64"]:
        if not isinstance(result, str):
            raise ValueError("Expected MCP audio")
        print(result)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
