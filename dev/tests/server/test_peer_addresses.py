import argparse
import unittest

from server import discovery, serve_options


class PeerAddressTests(unittest.TestCase):
    def test_existing_ipv4_forms(self):
        self.assertEqual(discovery.split_peer("10.0.0.2"), ("10.0.0.2", 8000))
        self.assertEqual(
            discovery.split_peer("10.0.0.2:9000"), ("10.0.0.2", 9000)
        )

    def test_ipv6_forms_are_unambiguous(self):
        self.assertEqual(discovery.split_peer("::1"), ("::1", 8000))
        self.assertEqual(discovery.split_peer("[::1]"), ("::1", 8000))
        self.assertEqual(discovery.split_peer("[::1]:9000"), ("::1", 9000))

        # A bare valid IPv6 literal is host-only. A port requires brackets.
        self.assertEqual(
            discovery.split_peer("::1:9000"), ("::1:9000", 8000)
        )
        with self.assertRaises(argparse.ArgumentTypeError):
            serve_options.parse_address("::1:9000")
        self.assertEqual(
            serve_options.parse_address("[::1]:9000"), "[::1]:9000"
        )

    def test_malformed_peer_addresses_are_rejected(self):
        for value in ("", "host:", "[::1]:bad", "::1:xyz"):
            with (
                self.subTest(value=value),
                self.assertRaises(argparse.ArgumentTypeError),
            ):
                serve_options.parse_peer(value)


if __name__ == "__main__":
    unittest.main()
