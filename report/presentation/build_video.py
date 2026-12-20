"""Assemble the narrated video from png/slideNN.png and audio/sNN_k.wav.

Each slide shows for its narration plus short pauses. Writes Group10_video.mp4
(subtitles burned in), Group10_subtitles.srt (for YouTube captions) and
timing.csv (slide start/end seconds) next to this script.
Requires: numpy, imageio-ffmpeg.
"""
import csv, pathlib, re, subprocess, wave
import numpy as np
import imageio_ffmpeg

here = pathlib.Path(__file__).resolve().parent
audio_dir, png_dir = here / "audio", here / "png"
LEAD, GAP, TAIL = 0.5, 0.35, 0.8  # seconds: before first segment, between segments, after last

text_of = dict(l.rstrip("\n").split("\t", 1) for l in open(here / "narration.tsv", encoding="utf8") if l.strip())
segs = list(text_of)
MAX_LINE = 24  # display units per subtitle cue (CJK char = 1, Latin char = 0.5)


def width(s):
    return sum(0.5 if ord(c) < 128 else 1 for c in s)


def cues_for(text):
    """Split one narration segment into subtitle lines at punctuation, merging short pieces."""
    pieces = [p for p in re.split(r"(?<=[，。；：？！])", text) if p.strip()]
    lines, cur = [], ""
    for p in pieces:
        if cur and width(cur + p) > MAX_LINE:
            lines.append(cur); cur = p
        else:
            cur += p
    lines.append(cur)
    return [l.strip().rstrip("，。；：、") for l in lines]


def srt_time(x):
    ms = int(round(x * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s_, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s_:02d},{ms:03d}"


cues = []  # (start, end, text)
slides = sorted({s.split("_")[0] for s in segs})

sr, track, rows, t = None, [], [], 0.0
for sl in slides:
    start = t
    parts = [s for s in segs if s.startswith(sl + "_")]
    for k, seg in enumerate(parts):
        with wave.open(str(audio_dir / f"{seg}.wav")) as w:
            assert w.getsampwidth() == 2 and w.getnchannels() == 1
            sr = sr or w.getframerate(); assert w.getframerate() == sr
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
        pad = LEAD if k == 0 else GAP
        track += [np.zeros(int(pad * sr), np.int16), pcm]
        t += pad
        # Spread the segment's duration over its subtitle lines by display width.
        dur, lines = len(pcm) / sr, cues_for(text_of[seg])
        total_w, c0 = sum(width(l) for l in lines), t
        for l in lines:
            c1 = c0 + dur * width(l) / total_w
            cues.append((c0, c1, l)); c0 = c1
        t += dur
    track.append(np.zeros(int(TAIL * sr), np.int16)); t += TAIL
    rows.append((sl, round(start, 3), round(t, 3)))

full = np.concatenate(track)
with wave.open(str(here / "narration_full.wav"), "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(full.tobytes())

with open(here / "timing.csv", "w", newline="", encoding="utf8") as f:
    csv.writer(f).writerows([("slide", "start_s", "end_s"), *rows])

srt = here / "Group10_subtitles.srt"
with open(srt, "w", encoding="utf8") as f:
    for n, (a, b, l) in enumerate(cues, 1):
        f.write(f"{n}\n{srt_time(a)} --> {srt_time(b)}\n{l}\n\n")

# ffmpeg concat list: each slide image held for its duration.
lst = here / "concat.txt"
with open(lst, "w", encoding="utf8") as f:
    for i, (sl, a, b) in enumerate(rows, 1):
        f.write(f"file '{(png_dir / f'slide{i:02d}.png').as_posix()}'\nduration {b - a:.3f}\n")
    f.write(f"file '{(png_dir / f'slide{len(rows):02d}.png').as_posix()}'\n")

out = here / "Group10_video.mp4"
# libass style for SRT (script resolution 384x288, scaled to 1080p): white bold text
# on a translucent dark box near the bottom edge.
STYLE = ("FontName=Microsoft JhengHei,Bold=1,FontSize=13,PrimaryColour=&H00FFFFFF,"
         "BorderStyle=3,Outline=1,Shadow=0,BackColour=&H66000000,OutlineColour=&H66000000,MarginV=8")
subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", str(lst), "-i", str(here / "narration_full.wav"),
                "-vf", "fps=30,subtitles=Group10_subtitles.srt:force_style='" + STYLE + "',format=yuv420p", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                "-tune", "stillimage", "-c:a", "aac", "-b:a", "160k", "-shortest",
                "-movflags", "+faststart", str(out)], check=True, cwd=here)
lst.unlink()
print(f"{len(cues)} subtitle cues -> {srt.name}")
print(f"{out.name}: {t:.1f} s ({int(t // 60)}:{t % 60:04.1f}), {len(rows)} slides")
