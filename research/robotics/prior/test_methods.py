import unittest
from audit import reconcile, schedule, NS
from methods import ledger, energy, economics


class Tests(unittest.TestCase):
    def test_cutoff(self):
        rows = [
            dict(
                robot="s0",
                phase="burst",
                request=i,
                scheduled=t,
                submitted=i * 300000000,
                received=(i + 1) * 300000000,
            )
            for i, t in list(schedule("burst", 0, 5, 240 * NS))[:800]
        ]

        def run():
            return reconcile(rows, "burst", 0, 5, 0, 240 * NS)

        self.assertEqual(run()["cutoff"], 160)
        rows.pop()
        self.assertEqual(run()["unknown"], 161)
        rows.pop(20)
        self.assertRaises(ValueError, run)

    def test_schedules(self):
        self.assertEqual(sum(len(list(schedule("random", i, 5, 240 * NS))) for i in range(5)), 2419)
        self.assertEqual(len(list(schedule("churn", 1, 5, 240 * NS))), 320)
        self.assertEqual(next(schedule("staggered", 1, 5, 240 * NS))[1], 10**8)

    def test_late(self):
        r = list(
            ledger(
                {0: 0, 1: 1, 2: 2},
                [(0, "submitted", 0), (0, "timeout", 5), (0, "received", 7), (1, "cutoff", 10)],
                10,
                5,
            )
        )
        self.assertEqual([v["outcome"] for v in r], ["late", "cutoff", "unknown"])

    def test_conflict(self):
        with self.assertRaises(ValueError):
            list(ledger({0: 0}, [(0, "expired", 2), (0, "submitted", 3)], 10, 1))

    def test_energy(self):
        self.assertEqual(energy([(0, 100), (3600, 200)], 3600, 3), (150, 50))
        self.assertRaises(ValueError, energy, [(0, 100), (2, 100)], 1, 1)
        self.assertIsNone(energy([(0, 0), (1, 0)], 1, 0)[1])

    def test_price(self):
        self.assertEqual(economics(100, 100, 30, 90, 500, 10, 10), (6, 5, 1))
        self.assertRaises(ValueError, economics, 100, 100, 30, 0, 500, 10, 10)


if __name__ == "__main__":
    unittest.main()
