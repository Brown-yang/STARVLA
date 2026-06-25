import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from starVLA.dataloader.gr00t_lerobot import video


class _Frame:
    def __init__(self, pts):
        self.pts = pts

    def to_ndarray(self, format):
        assert format == "rgb24"
        return np.full((2, 2, 3), self.pts, dtype=np.uint8)


class _Decoder:
    def __init__(self):
        self.frames = [_Frame(0), _Frame(1), _Frame(2), _Frame(3)]
        self.closed = False

    def __iter__(self):
        return iter(self.frames)

    def close(self):
        self.closed = True


class _CodecContext:
    def __init__(self):
        self.thread_count = 0
        self.closed = False

    def close(self):
        self.closed = True


class _Container:
    def __init__(self):
        self.codec_context = _CodecContext()
        self.stream = SimpleNamespace(time_base=0.1, codec_context=self.codec_context)
        self.streams = SimpleNamespace(video=[self.stream])
        self.decoder = _Decoder()
        self.closed = False

    def seek(self, *args, **kwargs):
        return None

    def decode(self, video):
        assert video == 0
        return self.decoder

    def close(self):
        self.closed = True


class PyAVCleanupTest(unittest.TestCase):
    def test_timestamp_decoder_is_bounded_and_closed_after_early_break(self):
        container = _Container()
        with mock.patch.object(video.av, "open", return_value=container):
            frames = video.get_frames_by_timestamps(
                "unused.mp4", [0.1, 0.2], video_backend="pyav"
            )

        self.assertEqual(frames.shape, (2, 2, 2, 3))
        self.assertEqual(container.codec_context.thread_count, 1)
        self.assertTrue(container.decoder.closed)
        self.assertTrue(container.codec_context.closed)
        self.assertTrue(container.closed)


if __name__ == "__main__":
    unittest.main()
