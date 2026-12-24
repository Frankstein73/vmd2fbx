import struct
import unittest

from vmd2fbx.dataset import compose, schedule, windows
from vmd2fbx.vmd import VmdBoneKey, VmdMotion, load_vmd_bytes
from vmd2fbx import bake_vmd_to_mixamo


class DatasetTests(unittest.TestCase):
    def test_show_and_ik_independent(self):
        data = (
            b"Vocaloid Motion Data 0002".ljust(50, b"\0")
            + bytes(20)
            + struct.pack("<I", 3)
            + struct.pack("<IBI20sB", 8, 0, 1, b"leg", 1)
            + struct.pack("<IBI", 0, 0, 0)
            + struct.pack("<IBI", 8, 1, 0)
        )
        m = load_vmd_bytes(data)
        self.assertEqual(m.ik_tracks, {"leg": [(8, True)]})
        self.assertEqual(list(windows(m.visibility, 10)), [(8, 10)])
        with self.assertRaises(ValueError):
            load_vmd_bytes(data[:-1])

    def test_show_hold(self):
        self.assertEqual(list(windows({}, 0)), [(0, 0)])
        self.assertEqual(
            list(windows({4: False, 3: True, 7: True, 11: False}, 10)), [(0, 3), (7, 10)]
        )

    def test_drama(self):
        spans = [(0, 2718), (2707, 6583)]
        ranges, review = schedule(spans, 6583)
        self.assertEqual(ranges, [(0, 2712), (2713, 6583)])
        self.assertEqual(review[0]["overlap"], [2707, 2718])
        self.assertEqual(schedule(spans, 6583, [2718])[0][1], (2718, 6583))

    def test_abutting_parts(self):
        spans = [(0, 2980), (2981, 5552)]
        self.assertEqual(schedule(spans, 5552), (spans, []))

    def test_bad_coverage(self):
        for spans in ([], [(0, 1), (3, 5)], [(0, 4)], [(0, 5), (1, 5)], [(1, 5)]):
            with self.assertRaises(ValueError):
                schedule(spans, 5)
        for cuts in ([], [0], [5], [2.5]):
            with self.assertRaises(ValueError):
                schedule([(0, 3), (2, 5)], 5, cuts)

    def test_absolute_time_preserved_at_cut(self):
        def motion(x):
            keys = [
                VmdBoneKey(t, (x + t, 0, 0), (0, 0, 0, 1), (20,) * 8 + (107,) * 8)
                for t in (0, 2, 3, 5)
            ]
            return VmdMotion("test", {"センター": keys}, max_frame=5)

        parts = [motion(0), motion(12)]
        merged = compose(parts, [(0, 2), (3, 5)])
        originals = [bake_vmd_to_mixamo(m) for m in parts]
        for t in range(6):
            expected = originals[int(t >= 3)]
            self.assertEqual(merged.hips_translations[t], expected.hips_translations[t])
            for name, track in merged.bone_rotations_deg.items():
                self.assertEqual(track[t], expected.bone_rotations_deg[name][t])
