"""Exercise the driver trace with an SDK substitute and no ROS installation."""

import importlib
import json
from pathlib import Path
import sys
import tempfile
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch


def load_driver():
    root = Path(__file__).resolve().parents[2] / "bootstrap"
    modules = {
        "fcntl": NS(),
        "rclpy": NS(),
        "rclpy.node": NS(Node=object),
        "rclpy.executors": NS(ExternalShutdownException=RuntimeError),
        "rcl_interfaces.msg": NS(ParameterDescriptor=object),
        "sensor_msgs.msg": NS(JointState=lambda: NS(header=NS())),
        "std_srvs.srv": NS(SetBool=NS(Request=object, Response=object), Trigger=NS()),
        "yaml": NS(),
    }
    with patch.dict(sys.modules, modules), patch.object(sys, "path", [str(root), *sys.path]):
        return importlib.import_module("arm_driver.arm_io")


class DriverDiagnosticsTest(unittest.TestCase):
    def hold_fixture(self):
        driver = load_driver()
        node = object.__new__(driver.ArmIoNode)
        node._config = NS(joint_names=["elbow_flex"], heartbeat_hz=10., control_hz=30.,
                          max_vel_rad_s={"elbow_flex": .35}, limit_rad={"elbow_flex": (-1.69, 1.69)})
        node._bus = Mock()
        node.get_logger = lambda: Mock()
        node._targets = {"elbow_flex": .65}
        node._commanded, node._measured = [.65], [.69]
        node._torque_enabled = True
        node._moving_to_target = node._hold_pending = False
        node._diagnostics = node._settled_pose = None
        node._last_target_stamp = 123
        node._last_write_time = node._last_target_time = node._last_feedback_time = time.monotonic()
        node._unchanged_since = node._last_write_time-.3
        return node

    def test_handoff_requires_recent_full_stationary_command(self):
        for key, value in (("_torque_enabled", False), ("_hold_pending", True),
                           ("_moving_to_target", True), ("_last_target_stamp", None),
                           ("_last_target_time", 0.), ("_last_feedback_time", 0.),
                           ("_unchanged_since", None), ("_measured", [.72])):
            node = self.hold_fixture()
            setattr(node, key, node._last_target_time if key == "_unchanged_since" else value)
            self.assertFalse(node._hold_settled(None, NS()).success, key)
            node._bus.write_positions.assert_not_called()
            self.assertIsNone(node._settled_pose)

    def test_successful_handoff_drifts_or_loses_feedback(self):
        for stale in (False, True):
            node = self.hold_fixture()
            response = node._hold_settled(None, NS())
            self.assertTrue(response.success)
            self.assertEqual(json.loads(response.message), {"stamp_ns": 123, "command": [.65]})
            node._bus.write_positions.assert_not_called()
            if stale:
                node._last_feedback_time -= .4
                node._control_step()
                node._bus.write_positions.assert_not_called()
                self.assertTrue(node._hold_pending)
                node._last_feedback_time = time.monotonic()
            else:
                node._measured = [.704]
            node._control_step()
            self.assertIsNone(node._settled_pose)
            self.assertEqual(node._bus.write_positions.call_args.args[0], node._measured)

    def test_lost_stream_still_enters_measured_hold(self):
        node = self.hold_fixture()
        node._last_target_time -= .3
        node._control_step()
        self.assertEqual(node._bus.write_positions.call_args.args[0], [.69])
        self.assertIsNone(node._last_target_time)

    def test_bus_and_driver_trace_preserve_sdk_calls(self):
        driver = load_driver()
        elbow, servo_id = "elbow_flex", 3
        config = NS(joint_names=[elbow], servo_id={elbow: servo_id},
                    ticks_per_rev=4096, center_tick=2048, sign={elbow: 1},
                    zero_offset_rad={elbow: 0.}, limit_rad={elbow: (-1.69, 1.69)},
                    max_vel_rad_s={elbow: .35}, control_hz=30, heartbeat_hz=10)
        bus = object.__new__(driver.FeetechBus)
        bus.config = config
        bus._controller = Mock()
        bus._controller.read_all_positions.return_value = {servo_id: 2623}
        bus._controller.write_position.return_value = {servo_id: True}
        clock = NS(nanoseconds=12_040_000_000,
                   to_msg=lambda: NS(sec=12, nanosec=40_000_000))
        node = object.__new__(driver.ArmIoNode)
        node._bus = bus
        node._config = config
        node._targets = {}
        node._torque_enabled = True
        node._hold_pending = False
        node._settled_pose = node._unchanged_since = node._last_target_time = None
        node._last_write_time = time.monotonic()
        node._diagnostic_target_stamps = {}
        node._state_publisher = Mock()
        node.get_clock = lambda: NS(now=lambda: clock)
        node.get_logger = lambda: Mock()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trace.jsonl"
            node._diagnostics = driver.DriverDiagnostics(path)
            try:
                node._read_and_publish()
                node._commanded = list(node._measured)
                node._on_target(NS(header=NS(stamp=NS(sec=12, nanosec=0)),
                                   position=[.835], name=[elbow]))
                node._control_step()
                successful_tx = bus.last_written_ticks.copy()
                bus._controller.write_position.return_value = {servo_id: False}
                node._control_step()
                self.assertEqual(bus.last_written_ticks, successful_tx)
            finally:
                node._diagnostics.close()
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            with self.assertRaises(FileExistsError):
                driver.DriverDiagnostics(path)
        self.assertEqual([r["event"] for r in rows],
                         ["feedback", "target_accepted", "command_written", "command_error", "end"])
        feedback, accepted, written, failed, end = rows
        self.assertEqual(feedback["position_tick"], {"3": 2623})
        self.assertEqual(feedback["stamp_ros_ns"], written["feedback_stamp_ros_ns"])
        self.assertEqual(accepted["source_stamp_ros_ns"], 12_000_000_000)
        self.assertEqual(written["target_source_stamp_ros_ns_by_name"], {elbow: 12_000_000_000})
        self.assertEqual(written["target_rad"], [.835])
        self.assertAlmostEqual(written["commanded_rad"][0],
                               feedback["measured_rad"][0] - .35/30)
        self.assertEqual(written["transmitted_goal_tick"], {"3": successful_tx[servo_id]})
        self.assertIn("servo write", failed["error"])
        for key in ("load_raw", "supply_voltage_v", "servo_goal_readback_tick"):
            self.assertIsNone(written[key])
        self.assertEqual([r["sequence"] for r in rows[:-1]], [1, 2, 3, 4])
        self.assertEqual(end["dropped"], 0)
        self.assertEqual(bus._controller.read_all_positions.call_count, 1)
        self.assertEqual(bus._controller.write_position.call_count, 2)
        self.assertEqual(bus._controller.mock_calls[1].args, (successful_tx,))
        self.assertEqual(len(bus._controller.mock_calls), 3)
