import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vision"))
from vision_common import GStreamerCapture, load_config, open_native_csi


class NativeCsiTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "CSI inherited frame FD requires Linux")
    def test_reads_fragmented_rows_without_padding_and_closes(self):
        # Two three-byte pixels and two padding bytes in each BGR row.
        source = (
            "import os,sys,time;"
            "fd=int(sys.argv[1].split('=')[1]);"
            "os.write(1, b'Argus startup log\\n');"
            "os.write(fd, bytes(range(5)));"
            "time.sleep(0.05);"
            "os.write(1, b'Argus log between frame fragments\\n');"
            "os.write(fd, bytes(range(5,16)));"
            "time.sleep(30)"
        )
        capture = GStreamerCapture([sys.executable, "-u", "-c", source], 2, 2)
        try:
            ok, frame = capture.read()
            self.assertTrue(ok)
            np.testing.assert_array_equal(frame, [[[0, 1, 2], [3, 4, 5]],
                                                  [[8, 9, 10], [11, 12, 13]]])
        finally:
            capture.release()
        self.assertFalse(capture.isOpened())

    @unittest.skipUnless(os.name == "posix", "CSI inherited frame FD requires Linux")
    def test_stalled_source_returns_before_process_exits(self):
        source = "import time; time.sleep(30)"
        capture = GStreamerCapture([sys.executable, "-u", "-c", source], 2, 2,
                                   frame_timeout=0.05)
        try:
            self.assertEqual(capture.read(), (False, None))
            self.assertTrue(capture.isOpened())
        finally:
            capture.release()

    def test_pipeline_preserves_sensor_and_capture_geometry(self):
        vision = Path(__file__).resolve().parents[1] / "vision"
        config = load_config(vision / "advanced_new.yaml", vision)
        with patch("vision_common.shutil.which", return_value="gst-launch-1.0"), \
                patch("vision_common.GStreamerCapture") as capture:
            open_native_csi(config, sensor_id=2)
        command, width, height = capture.call_args.args
        self.assertEqual(command[:2], ["gst-launch-1.0", "-q"])
        self.assertIn("sensor-id=2", command)
        self.assertIn("format=BGR", command)
        self.assertIn("fdsink", command)
        self.assertNotIn("fd=1", command)
        self.assertNotIn("appsink", command)
        self.assertEqual((width, height), (1920, 1080))


if __name__ == "__main__":
    unittest.main()
