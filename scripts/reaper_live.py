"""Narrow local bridge to the active REAPER tab. No general Lua execution endpoint."""

import math
import sys
import os
from pathlib import Path
import subprocess
import tempfile
import time
import unicodedata

EXE = Path("/Applications/REAPER.app/Contents/MacOS/REAPER")
# Arguments are data. Neither filenames nor client input are interpolated as Lua.
SCRIPT = r"""
local r=reaper
local root=debug.getinfo(1,'S').source:sub(2):match('(.*/)')
local request=io.open(root..'request','r')
if not request then return end
local requested=request:read('*l')
local cue=tonumber(request:read('*l'))
request:close()
local function result(message)
  local f=assert(io.open(root..'reply.tmp','w'))
  f:write(message)
  f:close()
  os.rename(root..'reply.tmp',root..'reply')
end
local function main()
  local p,path=r.EnumProjects(-1,'')
  if path~=requested then return result('Different project active') end
  local duration=r.GetProjectLength(p)
  if cue then
    if r.GetPlayStateEx(p)~=0 then return result('Transport must be stopped') end
    if cue<0 or cue>=duration then return result('Outside active timeline') end
    r.SetEditCurPos2(p,cue,true,false)
  end
  local _,sr=r.GetAudioDeviceInfo('SRATE')
  local function safe(v) return tostring(v):gsub('[\r\n\t]',' ') end
  local function row(...)
    local t={...}
    for k,v in ipairs(t) do t[k]=safe(v) end
    return table.concat(t,'\t')
  end
  local master=r.GetMasterTrack(p)
  local _,device=r.GetAudioDeviceInfo('IDENT_OUT')
  local rows={row('OK',r.GetAppVersion(),r.CountTracks(p),duration,r.IsProjectDirty(p),
      r.GetPlayStateEx(p),r.GetCursorPositionEx(p),tonumber(sr) or 0,
      r.GetMediaTrackInfo_Value(r.GetMasterTrack(p),'D_VOL'),r.GetMediaTrackInfo_Value(master,'B_MUTE'),
      r.GetNumAudioOutputs(),device or '',r.GetTrackNumSends(master,1),
      r.Track_GetPeakInfo(master,0),r.Track_GetPeakInfo(master,1))}
  for i=0,r.CountTracks(p)-1 do
    local tr=r.GetTrack(p,i)
    local _,name=r.GetTrackName(tr)
    local function get(k) return r.GetMediaTrackInfo_Value(tr,k) end
    local missing,active,offline=0,0,0
    local count=r.CountTrackMediaItems(tr)
    for j=0,count-1 do
      local item=r.GetTrackMediaItem(tr,j)
      local tk=r.GetActiveTake(item)
      local src=tk and r.GetMediaItemTake_Source(tk)
      if src and not r.TakeIsMIDI(tk) then
        local file=r.GetMediaSourceFileName(src)
        if file~='' and not r.file_exists(file) then missing=missing+1
        elseif r.GetMediaSourceSampleRate(src)<=0 then offline=offline+1 end
      end
      local a=r.GetMediaItemInfo_Value(item,'D_POSITION')
      local b=a+r.GetMediaItemInfo_Value(item,'D_LENGTH')
      local cursor=r.GetCursorPositionEx(p)
      if tk and a<=cursor and b>cursor and r.GetMediaItemInfo_Value(item,'B_MUTE')==0 then active=active+1 end
    end
    rows[#rows+1]=row(name,get('B_MUTE'),get('I_SOLO'),get('D_VOL'),get('D_PAN'),count,missing,active,offline)
  end
  result(table.concat(rows,'\n'))
end
local ok,err=pcall(main)
if not ok then result('REAPER could not inspect this project') end
r.defer(function()end)
"""


def db(g):
    return round(20 * math.log10(float(g)), 3) if float(g) > 0 else None


def parse(raw, score):
    rows = raw.splitlines()
    if not rows or not rows[0].startswith("OK\t"):
        raise ValueError("REAPER: " + raw[:120])
    _, ver, n, d, dirty, state, pos, sr, master, silent, *audio = rows[0].split("\t")
    if len(rows) != 1 + int(n):
        raise ValueError("Incomplete host response")
    tracks = []
    for i, line in enumerate(rows[1:], 1):
        name, mute, solo, gain, pan, count, missing, cover, *offline = line.split("\t")
        tracks.append(
            dict(
                track=i,
                name=name,
                muted=bool(float(mute)),
                solo=bool(float(solo)),
                fader_db=db(gain),
                pan=float(pan),
                items=int(count),
                missing=int(missing),
                offline=int(offline[0]) if offline else 0,
                items_at_cursor=int(cover),
            )
        )
    expected = score["tracks"]
    same = [unicodedata.normalize("NFC", t["name"]) for t in tracks] == [
        unicodedata.normalize("NFC", t["name"]) for t in expected
    ]
    return dict(
        host=ver,
        tracks=tracks,
        track_count=len(tracks),
        duration=float(d),
        device_rate=int(float(sr)),
        device_outputs=int(audio[0]) if audio else None,
        device_name=audio[1] if audio else None,
        master_hardware_sends=int(audio[2]) if audio else None,
        master_peak_dbfs=[db(v) for v in audio[3:5]]
        if audio and int(state) & 1
        else None,
        offline_items=sum(t["offline"] for t in tracks),
        dirty=bool(int(dirty)),
        play_state=int(state),
        cursor=float(pos),
        master_db=db(master),
        master_muted=bool(float(silent)),
        names_match=same,
        missing_files=sum(t["missing"] for t in tracks),
        muted_tracks=[t["track"] for t in tracks if t["muted"]],
        solo_tracks=[t["track"] for t in tracks if t["solo"]],
        mute_differences=[
            i
            for i, (t, u) in enumerate(zip(tracks, expected), 1)
            if t["muted"] != bool(u.get("muted"))
        ]
        if same
        else None,
    )


def inspect(path, score, cue=None):
    if sys.platform != "darwin":
        raise NotImplementedError("Live inspection requires macOS. Open the RPP manually for playback.")
    folder = path.resolve().parent
    projects = [
        p
        for p in folder.iterdir()
        if p.suffix.lower() == ".rpp" and p.is_file() and not p.is_symlink()
    ]
    if len(projects) != 1 or any(ch in str(projects[0]) for ch in "\r\n\t"):
        raise ValueError("Expected one local RPP next to the score")
    if cue is not None and not 0 <= cue < score["duration"]:
        raise ValueError("Position outside song")
    if (
        not EXE.exists()
        or subprocess.run(
            ["/usr/bin/pgrep", "-x", "REAPER"], stdout=subprocess.DEVNULL, timeout=3
        ).returncode
    ):
        raise ValueError("Open this project in REAPER first")
    with tempfile.TemporaryDirectory(dir=folder, prefix=".live-") as tmp:
        td = Path(tmp)
        script = td / "inspect.lua"
        script.write_text(SCRIPT)
        (td / "request").write_text(
            str(projects[0]) + "\n" + ("" if cue is None else str(float(cue))) + "\n"
        )
        # macOS REAPER finds the running instance via a FIFO in the login
        # user's temp directory. Stdio MCP clients often strip TMPDIR.
        env = os.environ.copy()
        env["TMPDIR"] = subprocess.check_output(
            ["/usr/bin/getconf", "DARWIN_USER_TEMP_DIR"], text=True, timeout=3
        ).strip()
        subprocess.run(
            [str(EXE), "-nonewinst", "-noactivate", str(script)],
            env=env,
            timeout=5,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        end = time.monotonic() + 8
        while time.monotonic() < end:
            reply = td / "reply"
            if reply.exists():
                data = parse(reply.read_text(), score)
                if cue is not None and abs(data["cursor"] - cue) > 0.001:
                    raise ValueError("REAPER did not confirm cue")
                return data
            time.sleep(0.075)
        raise TimeoutError("REAPER did not respond. Check the active tab and dialogs.")
