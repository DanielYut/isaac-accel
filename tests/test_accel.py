import dataclasses
import json
import tempfile
import unittest
import warnings
from unittest import mock

import numpy as np
import torch

import isaac_accel as ia
from isaac_accel import registry, store, tuner

CUDA = torch.cuda.is_available()


class Base(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.dir = t.name

    def acc(self, **kw):
        return ia.Accelerator(cache_dir=self.dir, **kw)

    def fake_op(self, *impls):
        self.addCleanup(registry._IMPLS.pop, "fake", None)
        for name, fn in impls:
            ia.register("fake", name, "cpu")(lambda fn=fn: fn)


class OpsTest(Base):
    def impls(self, op):
        return [i for i in registry.implementations(op) if i.available(CUDA)]

    def test_depth_known_values(self):
        depth = np.full((2, 3, 4), 2.0, np.float32)
        for impl in self.impls("depth_to_points"):
            with self.subTest(impl.name):
                x = torch.from_numpy(depth).cuda() if impl.device == "cuda" else depth
                p = np.asarray(torch.as_tensor(impl.factory(fx=2, fy=4, cx=1, cy=1)(x)).cpu())
                np.testing.assert_allclose(p[1, 2, 3], [2.0, 0.5, 2.0])  # u=3, v=2
                np.testing.assert_allclose(p[0, 0, 0], [-1.0, -0.5, 2.0])

    def test_raycast_known_values(self):
        pts = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], np.float32)
        tri = np.array([[0, 1, 2], [0, 2, 3]])
        s = np.sqrt(0.5)
        org = np.array([[0.1, 0.2, 3], [5, 5, 3], [-0.7, 0.1, 1]], np.float32)
        dirs = np.array([[0, 0, -1], [0, 0, -1], [s, 0, -s]], np.float32)
        for impl in self.impls("raycast"):
            with self.subTest(impl.name):
                a = [torch.from_numpy(x).cuda() if impl.device == "cuda" else x for x in (org, dirs)]
                d = np.asarray(torch.as_tensor(impl.factory(points=pts, triangles=tri, max_dist=50.0)(*a)).cpu())
                np.testing.assert_allclose(d, [3, 50, np.sqrt(2)], rtol=1e-5)

    def test_results_do_not_share_memory(self):
        for impl in self.impls("depth_to_points"):
            with self.subTest(impl.name):
                f = impl.factory(fx=1, fy=1, cx=0, cy=0)
                mk = lambda v: torch.full((1, 4, 4), v, device=impl.device) if impl.device == "cuda" \
                    else np.full((1, 4, 4), v, np.float32)
                first = f(mk(1.0))
                f(mk(2.0))
                self.assertEqual(float(first[0, 0, 0, 2]), 1.0)

    def test_infinite_depth_is_tuned_without_rejecting_backends(self):
        d = np.ones((1, 8, 8), np.float32)
        d[0, :4] = np.inf
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            warnings.filterwarnings("ignore", message="invalid value")
            self.acc().op("depth_to_points", fx=8, fy=8, cx=4, cy=4)(d)


class TunerTest(Base):
    def test_wrong_and_broken_backends_are_not_used(self):
        def broken(x):
            raise MemoryError("boom")
        self.fake_op(("ref", lambda x: x * 2), ("wrong", lambda x: x), ("broken", broken))
        op = self.acc().op("fake")
        with self.assertWarns(UserWarning):
            y = op(np.ones(4, np.float32))
        self.assertEqual(y.tolist(), [2] * 4)
        self.assertEqual(set(op.choices.values()), {"ref"})

    def test_fastest_wins_and_is_remembered(self):
        import time
        calls = []

        def slow(x):
            time.sleep(0.02)
            calls.append(1)
            return x * 2
        self.fake_op(("slow", slow), ("fast", lambda x: x * 2))
        x = np.ones(4, np.float32)
        op = self.acc().op("fake")
        op(x)
        self.assertEqual(set(op.choices.values()), {"fast"})
        calls.clear()
        again = self.acc().op("fake")
        again(x)
        self.assertEqual((set(again.choices.values()), calls), ({"fast"}, []))

    def test_other_hardware_has_its_own_profile(self):
        a = self.acc()
        b = self.acc(hardware=dataclasses.replace(a.hw, ram_mb=a.hw.ram_mb * 2))
        self.assertNotEqual(a.profile_path, b.profile_path)

    def test_damaged_profile_is_ignored(self):
        a = self.acc()
        a.profile_path.write_text("{oops")
        with self.assertWarns(UserWarning):
            self.assertEqual(self.acc().profile, {})

    def test_cpu_only_machine(self):
        acc = self.acc(use_gpu=False)
        op = acc.op("depth_to_points", fx=8, fy=8, cx=4, cy=4)
        self.assertIsInstance(op(np.ones((1, 8, 8), np.float32)), np.ndarray)
        self.assertTrue(set(op.choices.values()) <= {"numpy", "torch-cpu"})
        with self.assertRaises(RuntimeError):
            op(np.ones((1, 8, 8), np.float32), out="cuda")

    @unittest.skipUnless(CUDA, "needs CUDA")
    def test_no_free_vram_falls_back_to_cpu(self):
        with mock.patch.object(tuner, "free_vram", return_value=0):
            op = self.acc().op("depth_to_points", fx=8, fy=8, cx=4, cy=4)
            y = op(torch.ones((1, 8, 8), device="cuda"))
        self.assertTrue(y.is_cuda)
        self.assertTrue(set(op.choices.values()) <= {"numpy", "torch-cpu"})


class StoreTest(Base):
    def test_same_batches_everywhere(self):
        data = np.random.default_rng(0).integers(0, 256, (20, 6, 5, 3), np.uint8)
        idx = [3, 19, 3, 0]
        for place in ["ram", "disk"] + ["vram"] * CUDA:
            with self.subTest(place), ia.FrameStore(20, (6, 5, 3), place=place, directory=self.dir) as s:
                s.append(data[:12])
                s.append(data[12:])
                first = s.batch(idx)
                s.batch([1, 2, 4, 5])  # must not overwrite the first batch
                np.testing.assert_allclose(first.cpu().numpy(), data[idx] / 255, atol=1e-6)
                with self.assertRaises(IndexError):
                    s.batch([20])
                with self.assertRaises(IndexError):
                    s.append(data[:1])

    def test_placement_follows_free_memory(self):
        for vram, ram, expect in [(10**6, 10**6, "vram"), (0, 10**6, "ram"), (0, 0, "disk")]:
            with mock.patch.object(store, "free_vram", return_value=vram), \
                    mock.patch.object(store, "free_ram", return_value=ram), self.subTest(expect):
                if expect == "vram" and not CUDA:
                    continue
                with ia.FrameStore(10, (8, 8, 3), cuda=CUDA, directory=self.dir) as s:
                    self.assertEqual(s.place, expect)


class PhysxBuffersTest(unittest.TestCase):
    def test_sizes(self):
        for n in (1, 3, 64, 4096):
            b = ia.physx_buffers(n)
            self.assertTrue(all(v & (v - 1) == 0 for v in b.values()))  # powers of two
            self.assertGreaterEqual(b["gpu_max_rigid_contact_count"], n * 2048)
        with self.assertRaises(ValueError):
            ia.physx_buffers(0)


if __name__ == "__main__":
    unittest.main()
