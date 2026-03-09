"""Patch pyannote.audio io.py to use torchaudio fallback when torchcodec is broken.

torchcodec 0.10 requires torch 2.10, but pyannote 4.0 forces torch 2.8.
This adds torchaudio-based fallback stubs for AudioDecoder, AudioStreamMetadata,
and AudioSamples so diarization works without torchcodec.
"""

import pathlib

FALLBACK_CODE = '''
    # --- torchaudio fallback for torchcodec (ABI mismatch with torch 2.8) ---
    import dataclasses
    import soundfile as sf

    @dataclasses.dataclass
    class AudioStreamMetadata:
        sample_rate: int = 0
        num_channels: int = 0
        num_frames: int = 0
        duration_seconds_from_header: float = 0.0

    @dataclasses.dataclass
    class AudioSamples:
        data: "Tensor" = None
        sample_rate: int = 0

    class AudioDecoder:
        def __init__(self, source):
            self._source = source
            self._metadata = None

        @property
        def metadata(self):
            if self._metadata is None:
                info = sf.info(self._source)
                self._metadata = AudioStreamMetadata(
                    sample_rate=info.samplerate,
                    num_channels=info.channels,
                    num_frames=info.frames,
                    duration_seconds_from_header=info.duration,
                )
            return self._metadata

        def get_all_samples(self):
            waveform, sr = torchaudio.load(self._source)
            return AudioSamples(data=waveform, sample_rate=sr)

        def get_samples_played_in_range(self, start_seconds, end_seconds):
            meta = self.metadata
            sr = meta.sample_rate
            frame_offset = int(start_seconds * sr)
            num_frames = int((end_seconds - start_seconds) * sr)
            waveform, sr = torchaudio.load(
                self._source, frame_offset=frame_offset, num_frames=num_frames
            )
            return AudioSamples(data=waveform, sample_rate=sr)
'''

p = pathlib.Path(
    "/usr/local/lib/python3.12/dist-packages/pyannote/audio/core/io.py"
)
src = p.read_text()

# Replace the bare except block that just warns with one that also defines fallbacks
OLD = '''except Exception as e:
    warnings.warn(
        "\\ntorchcodec is not installed correctly so built-in audio decoding will fail. Solutions are:\\n"
        "* use audio preloaded in-memory as a {'waveform': (channel, time) torch.Tensor, 'sample_rate': int} dictionary;\\n"
        "* fix torchcodec installation. Error message was:\\n\\n"
        f"{e}"
    )'''

NEW = '''except Exception as e:
    warnings.warn(
        "\\ntorchcodec is not installed correctly, using torchaudio fallback. Error was:\\n"
        f"{e}"
    )
''' + FALLBACK_CODE

if OLD in src:
    src = src.replace(OLD, NEW)
    p.write_text(src)
    print("Patched pyannote io.py with torchaudio fallback for AudioDecoder")
else:
    print("WARNING: Could not find expected pattern in io.py - patch not applied")
    print("Searching for except block...")
    for i, line in enumerate(src.split("\n"), 1):
        if "torchcodec is not installed" in line:
            print(f"  Found at line {i}: {line.strip()}")
