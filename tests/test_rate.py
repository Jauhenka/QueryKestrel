import tempfile
import unittest
from pathlib import Path


class RateTests(unittest.TestCase):
    def test_cross_instance_waits_for_provider_interval(self):
        from querykestrel.rate import ProviderRateGate

        now = [100.0]
        waits = []

        def sleep(x):
            waits.append(x)
            now[0] += x

        with tempfile.TemporaryDirectory() as d:
            a = ProviderRateGate(Path(d), clock=lambda: now[0], sleep=sleep)
            b = ProviderRateGate(Path(d), clock=lambda: now[0], sleep=sleep)
            a.wait("openlibrary.org")
            b.wait("openlibrary.org")
        self.assertEqual(len(waits), 1)
        self.assertGreaterEqual(waits[0], 1.0)

    def test_unmanaged_host_has_no_provider_delay(self):
        from querykestrel.rate import ProviderRateGate

        with tempfile.TemporaryDirectory() as d:
            g = ProviderRateGate(Path(d), sleep=lambda x: self.fail("unexpected wait"))
            g.wait("example.org")
