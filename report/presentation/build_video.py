"""Assemble the narrated video from png/slideNN.png and audio/sNN_k.wav.

Each slide shows for its narration plus short pauses. Writes Group10_video.mp4
and timing.csv (slide start/end seconds) next to this script.
Requires: numpy, imageio-ffmpeg.
"""
import csv, pathlib, subprocess, wave
import numpy as np
import imageio_ffmpeg

here = pathlib.Path(__file__).resolve().parent
audio_dir, png_dir = here / "audio", here / "png"
LEAD, GAP, TAIL = 0.5, 0.35, 0.8  # seconds: before first segment, between segments, after last

segs = [l.split("\t", 1)[0] for l in open(here / "narration.tsv", encoding="utf8") if l.strip()]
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
        t += pad + len(pcm) / sr
    track.append(np.zeros(int(TAIL * sr), np.int16)); t += TAIL
    rows.append((sl, round(start, 3), round(t, 3)))

full = np.concatenate(track)
with wave.open(str(here / "narration_full.wav"), "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr); w.writeframes(full.tobytes())

with open(here / "timing.csv", "w", newline="", encoding="utf8") as f:
    csv.writer(f).writerows([("slide", "start_s", "end_s"), *rows])

# ffmpeg concat list: each slide image held for its duration.
lst = here / "concat.txt"
with open(lst, "w", encoding="utf8") as f:
    for i, (sl, a, b) in enumerate(rows, 1):
        f.write(f"file '{(png_dir / f'slide{i:02d}.png').as_posix()}'\nduration {b - a:.3f}\n")
    f.write(f"file '{(png_dir / f'slide{len(rows):02d}.png').as_posix()}'\n")

out = here / "Group10_video.mp4"
subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
                "-f", "concat", "-safe", "0", "-i", str(lst), "-i", str(here / "narration_full.wav"),
                "-vf", "fps=30,format=yuv420p", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                "-tune", "stillimage", "-c:a", "aac", "-b:a", "160k", "-shortest",
                "-movflags", "+faststart", str(out)], check=True)
lst.unlink()
print(f"{out.name}: {t:.1f} s ({int(t // 60)}:{t % 60:04.1f}), {len(rows)} slides")
