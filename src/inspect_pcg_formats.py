from pathlib import Path
from collections import Counter
import soundfile as sf

DATASET = Path("data/pcg_raw/training")

print("\nPCG WAV FORMAT INSPECTION")
print("=" * 55)

for folder in sorted(DATASET.glob("training-*")):

    formats = Counter()
    durations = []

    for wav in folder.glob("*.wav"):
        try:
            info = sf.info(wav)

            formats[
                (
                    info.samplerate,
                    info.channels,
                    info.format,
                    info.subtype
                )
            ] += 1

            durations.append(info.duration)

        except Exception as error:
            print("Error:", wav.name, error)

    print(f"\n{folder.name}")
    print("-" * 40)

    for format_info, count in formats.items():
        print(format_info, ":", count)

    if durations:
        print("Median duration:", round(
            sorted(durations)[len(durations)//2], 3
        ))

print("\nINSPECTION COMPLETE")
