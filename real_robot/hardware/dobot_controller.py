import re
import socket
import threading
import time

import numpy as np


class ConnectionLostError(Exception):
    pass


class DobotController:

    DASHBOARD_PORT = 29999

    MAX_SPEED: int = 70
    MAX_ACC: int = 50
    MIN_Z_MM: float = 30.0
    MAX_SINGLE_STEP_MM: float = 300.0

    RECONNECT_RETRIES: int = 5
    RECONNECT_INTERVAL: float = 3.0

    HEARTBEAT_INTERVAL: float = 2.0
    HEARTBEAT_FAIL_MAX: int = 3

    def __init__(self, ip: str, timeout: float = 5.0):
        self.ip = ip
        self.timeout = timeout
        self.HEARTBEAT_AUTO_RECONNECT = False

        self._dash_sock: socket.socket | None = None
        self._lock = threading.Lock()

        self.current_pose: np.ndarray | None = None
        self.modbus_idx: int = -1
        self.is_connected: bool = False

        self._hb_thread: threading.Thread | None = None
        self._hb_stop_evt: threading.Event = threading.Event()
        self._hb_fail_cnt: int = 0

        self.on_disconnect_cb = None

    def connect(self):
        self._dash_sock = self._make_socket(self.DASHBOARD_PORT)
        self.is_connected = True
        self._hb_fail_cnt = 0
        self._start_heartbeat()

    def disconnect(self):
        self._stop_heartbeat()
        if self.modbus_idx >= 0:
            try:
                self._raw_dashboard_cmd(f"ModbusClose({self.modbus_idx})")
            except Exception:
                pass
            self.modbus_idx = -1

        if self._dash_sock:
            try:
                self._dash_sock.close()
            except Exception:
                pass
        self._dash_sock = None
        self.is_connected = False

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *_):
        self.disconnect()

    def _start_heartbeat(self):
        self._hb_stop_evt.clear()
        self._hb_thread = threading.Thread(
            target=self._heartbeat_loop, daemon=True, name="dobot-heartbeat"
        )
        self._hb_thread.start()

    def _stop_heartbeat(self):
        self._hb_stop_evt.set()
        if self._hb_thread and self._hb_thread.is_alive():
            self._hb_thread.join(timeout=5.0)
        self._hb_thread = None

    def _heartbeat_loop(self):
        while not self._hb_stop_evt.wait(self.HEARTBEAT_INTERVAL):
            try:
                with self._lock:
                    if self._dash_sock is None:
                        break
                    self._flush_socket(self._dash_sock)
                    resp = self._send_cmd(self._dash_sock, "GetPose()")
                if resp and resp.startswith("0,{"):
                    self._hb_fail_cnt = 0
                else:
                    self._hb_fail_cnt += 1
            except Exception:
                self._hb_fail_cnt += 1

            if self._hb_fail_cnt >= self.HEARTBEAT_FAIL_MAX:
                self.is_connected = False
                if self.on_disconnect_cb:
                    try:
                        self.on_disconnect_cb()
                    except Exception:
                        pass
                self._hb_stop_evt.set()
                if bool(getattr(self, "HEARTBEAT_AUTO_RECONNECT", False)):
                    self._try_reconnect()
                break

    def _try_reconnect(self):
        for _ in range(self.RECONNECT_RETRIES):
            time.sleep(self.RECONNECT_INTERVAL)
            try:
                try:
                    self._dash_sock.close()
                except Exception:
                    pass
                with self._lock:
                    self._dash_sock = self._make_socket(self.DASHBOARD_PORT)
                    self.is_connected = True
                    self._hb_fail_cnt = 0
                self._start_heartbeat()
                return
            except Exception:
                pass

        raise ConnectionLostError()

    def _make_socket(self, port: int) -> socket.socket:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect((self.ip, port))
        self._flush_socket(sock)
        return sock

    @staticmethod
    def _flush_socket(sock: socket.socket, flush_timeout: float = 0.1):
        original = sock.gettimeout()
        sock.settimeout(flush_timeout)
        try:
            while True:
                data = sock.recv(4096)
                if not data:
                    break
        except Exception:
            pass
        sock.settimeout(original)

    def _send_cmd(self, sock: socket.socket, cmd: str) -> str:
        payload = (cmd.strip() + "\n").encode("utf-8")
        sock.sendall(payload)
        try:
            response = sock.recv(4096)
        except socket.timeout:
            response = b""
        return response.decode("utf-8", errors="replace").strip()

    def _send_with_retry(self, sock_attr: str, cmd: str, retries: int = 2) -> str:
        for attempt in range(retries + 1):
            if not self.is_connected:
                raise ConnectionLostError()
            try:
                with self._lock:
                    sock = getattr(self, sock_attr)
                    if sock is None:
                        raise ConnectionLostError()
                    return self._send_cmd(sock, cmd)
            except (OSError, BrokenPipeError, ConnectionResetError) as e:
                self.is_connected = False
                if attempt < retries:
                    for _ in range(int(self.RECONNECT_INTERVAL * self.RECONNECT_RETRIES / 0.5)):
                        if self.is_connected:
                            break
                        time.sleep(0.5)
                else:
                    raise ConnectionLostError() from e
        return ""

    def _raw_dashboard_cmd(self, cmd: str) -> str:
        if self._dash_sock:
            try:
                return self._send_cmd(self._dash_sock, cmd)
            except Exception:
                pass
        return ""

    def dashboard_cmd(self, cmd: str) -> str:
        return self._send_with_retry("_dash_sock", cmd)

    def move_cmd(self, cmd: str) -> str:
        return self._send_with_retry("_dash_sock", cmd)

    def enable_robot(self):
        return self.dashboard_cmd("EnableRobot()")

    def disable_robot(self):
        return self.dashboard_cmd("DisableRobot()")

    def clear_error(self):
        return self.dashboard_cmd("ClearError()")

    def reset_robot(self):
        return self.dashboard_cmd("ResetRobot()")

    def get_error_id(self) -> str:
        return self.dashboard_cmd("GetErrorID()")

    def robot_mode(self) -> str:
        return self.dashboard_cmd("RobotMode()")

    def speed_factor(self, ratio: int):
        ratio = min(ratio, self.MAX_SPEED)
        assert 1 <= ratio <= 100
        return self.dashboard_cmd(f"SpeedFactor({ratio})")

    def set_do(self, index: int, status: int):
        return self.dashboard_cmd(f"DO({index},{status})")

    def update_pose_from_robot(self) -> bool:
        with self._lock:
            if self._dash_sock is None:
                return False
            self._flush_socket(self._dash_sock)
        resp = self.dashboard_cmd("GetPose()")
        if resp and resp.startswith("0,{"):
            for match in re.finditer(r"\{([^{}]*)\}", resp):
                try:
                    vals = [float(x) for x in match.group(1).split(",")]
                    if len(vals) >= 6:
                        self.current_pose = np.array(vals[:6])
                        return True
                except Exception:
                    pass
        return False

    def get_pose(self) -> dict:
        if not self.update_pose_from_robot():
            return {}
        if self.current_pose is None:
            return {}
        return dict(zip(["x", "y", "z", "rx", "ry", "rz"], self.current_pose.tolist()))

    def wait_for_valid_pose(self, min_z: float = 10.0, retries: int = 10, interval: float = 1.0):
        for _ in range(retries):
            if self.update_pose_from_robot():
                if abs(self.current_pose[2]) > min_z:
                    return
            time.sleep(interval)
        raise RuntimeError()

    def _check_target(self, x: float, y: float, z: float):
        if z < self.MIN_Z_MM:
            raise ValueError()
        if self.current_pose is not None:
            dist = float(np.linalg.norm(
                np.array([x, y, z]) - self.current_pose[:3]
            ))
            if dist > self.MAX_SINGLE_STEP_MM:
                raise ValueError()

    def _clamp_speed(self, speed: int, acc: int) -> tuple[int, int]:
        speed = max(1, min(speed, self.MAX_SPEED))
        acc = max(1, min(acc, self.MAX_ACC))
        return speed, acc

    def mov_j(self, x: float, y: float, z: float, rx: float, ry: float, rz: float,
              speed: int = 15, acc: int = 15, cp: int = 0) -> str:
        self._check_target(x, y, z)
        speed, acc = self._clamp_speed(speed, acc)
        cmd = f"MovJ(pose={{{x},{y},{z},{rx},{ry},{rz}}},v={speed},a={acc},cp={cp})"
        return self.move_cmd(cmd)

    def mov_l(self, x: float, y: float, z: float, rx: float, ry: float, rz: float,
              speed: int = 10, acc: int = 10, cp: int = 0) -> str:
        self._check_target(x, y, z)
        speed, acc = self._clamp_speed(speed, acc)
        cmd = f"MovL(pose={{{x},{y},{z},{rx},{ry},{rz}}},v={speed},a={acc},cp={cp})"
        return self.move_cmd(cmd)

    def servo_p(self, pose: np.ndarray):
        cmd = "ServoP({:.3f},{:.3f},{:.3f},{:.3f},{:.3f},{:.3f})\n".format(*pose)
        with self._lock:
            if self._dash_sock:
                self._dash_sock.sendall(cmd.encode("utf-8"))

    def sync(self) -> str:
        self.wait_arrive()
        return "ok"

    def stop(self):
        try:
            with self._lock:
                if self._dash_sock:
                    self._dash_sock.sendall(b"Stop()\n")
        except Exception:
            pass

    def wait_arrive(self, poll_interval: float = 0.3, timeout: float = 60.0):
        start = time.time()
        while time.time() - start < timeout:
            try:
                mode = self.robot_mode()
                m = re.search(r"\{(\d+)\}", mode)
                if m and int(m.group(1)) == 5:
                    self.update_pose_from_robot()
                    return
            except Exception:
                pass
            time.sleep(poll_interval)

    def init_gripper(self, modbus_host: str = "127.0.0.1", modbus_port: int = 60000,
                     slave_id: int = 1, retries: int = 3) -> bool:
        for _ in range(retries):
            resp = self.dashboard_cmd(
                f"ModbusCreate({modbus_host},{modbus_port},{slave_id},1)"
            )
            if resp and "{" in resp and "ModbusCreate" in resp:
                try:
                    self.modbus_idx = int(re.search(r"\{(\d+)\}", resp).group(1))
                    break
                except Exception:
                    pass
            time.sleep(1.0)
        else:
            return False

        self.dashboard_cmd(f'SetHoldRegs({self.modbus_idx},256,1,{{165}},"U16")')
        time.sleep(2.0)
        return True

    def gripper_close(self):
        if self.modbus_idx < 0:
            return
        self.stop()
        time.sleep(0.3)
        self.dashboard_cmd(f'SetHoldRegs({self.modbus_idx},259,1,{{0}},"U16")')
        time.sleep(1.5)

    def gripper_open(self):
        if self.modbus_idx < 0:
            return
        self.stop()
        time.sleep(0.3)
        self.dashboard_cmd(f'SetHoldRegs({self.modbus_idx},259,1,{{1000}},"U16")')
        time.sleep(1.5)

    def gripper_release_now(self):
        if self.modbus_idx < 0:
            return
        self.dashboard_cmd(f'SetHoldRegs({self.modbus_idx},259,1,{{1000}},"U16")')

    def init_robot(self, speed: int = 15, use_gripper: bool = True) -> bool:
        self.dashboard_cmd("ClearError()")
        safe_speed, _ = self._clamp_speed(speed, speed)
        self.dashboard_cmd(f"SpeedFactor({safe_speed})")
        self.dashboard_cmd("User(0)")
        self.dashboard_cmd("Tool(0)")
        time.sleep(1.0)

        with self._lock:
            if self._dash_sock:
                for i in range(5):
                    try:
                        self._dash_sock.sendall(f"ModbusClose({i})\n".encode("utf-8"))
                    except Exception:
                        pass
                    time.sleep(0.05)
        time.sleep(1.0)

        self.enable_robot()
        time.sleep(3.0)

        if use_gripper:
            self.init_gripper()

        self.wait_for_valid_pose()
        return True
