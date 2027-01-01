import unittest
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from shared_serial import Broker, spatial_predictor


class TestBroker(unittest.TestCase):
    def setUp(self):
        self.t = 1
        self.calls = []
        self.buf = np.zeros((8, 7))

    def predict(self, value):
        self.calls.append(value[0])
        self.t += 5
        self.buf.fill(value[0])
        return dict(physical=self.buf, normalized=self.buf)

    def test_concurrent_clients(self):
        b = Broker(self.predict, 32, lambda: self.t)
        with ThreadPoolExecutor(8) as pool:
            futures = list(pool.map(lambda i: b.submit(str(i), 0, [i], 1000), range(32)))
        for f in futures:
            b.serve_one(0)
        for i, f in enumerate(futures):
            self.assertEqual(f.result().key, (str(i), 0))
            self.assertTrue((f.result().actions["physical"] == i).all())

    def test_edf(self):
        b = Broker(self.predict, 2, lambda: self.t, True)
        obs = [3]
        a = b.submit("A", 0, obs, 10)
        obs[0] = 4
        c = b.submit("B", 0, obs, 8)
        self.assertEqual(b.submit("C", 1, obs, 20).result().status, "rejected")
        b.serve_one(0)
        b.serve_one(0)
        self.assertEqual(self.calls, [4, 3])
        self.assertEqual(c.result().status, "ready")
        self.assertEqual(a.result().status, "late")
        self.assertIsNone(a.result().actions)

    def test_expired_duplicate(self):
        b = Broker(self.predict, 2, lambda: self.t)
        f = b.submit("A", 1, [1], 1)
        self.assertRaises(ValueError, b.submit, "A", 1, [1], 10)
        b.serve_one(0)
        self.assertEqual(f.result().status, "expired")
        self.assertFalse(self.calls)

    def test_invalid(self):
        for bad in [np.zeros((5, 7)), np.full((8, 7), np.nan)]:
            b = Broker(lambda _: dict(physical=bad, normalized=bad), 1, lambda: 1)
            f = b.submit("A", 0, {}, 10)
            b.serve_one(0)
            self.assertRaises(ValueError, f.result)

    def test_adapter(self):
        class Model:
            def preprocess_observation(self, images, state):
                return list(images.values()) + [state]

            def preprocess_instruction(self, task):
                return task

            def submit_inference(self, x, y):
                return x + [y]

        self.assertEqual(
            spatial_predictor(Model())(dict(wrist=2, agentview=1, state=3, task=4)), [1, 2, 3, 4]
        )


if __name__ == "__main__":
    unittest.main()
