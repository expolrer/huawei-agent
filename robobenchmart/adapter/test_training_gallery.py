import unittest
from training_gallery_server import byte_range


class RangeTests(unittest.TestCase):
    def test_full(self):self.assertIsNone(byte_range(None,100))
    def test_prefix(self):self.assertEqual(byte_range('bytes=0-9',100),(0,9))
    def test_open_end(self):self.assertEqual(byte_range('bytes=60-',100),(60,99))
    def test_suffix(self):self.assertEqual(byte_range('bytes=-10',100),(90,99))
    def test_clamp(self):self.assertEqual(byte_range('bytes=0-999',100),(0,99))
    def test_invalid(self):
        for value in ['bytes=100-','bytes=5-2','bytes=0-1,3-4','bytes=-','bytes=-0']:
            with self.assertRaises(ValueError):byte_range(value,100)


if __name__=='__main__':unittest.main()
