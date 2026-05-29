#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
双云台人脸跟踪 GUI（直联优化版）
- 俯仰轴 MG4010E (ID=1) ±45° 软件限位
- 偏航轴 MG4010E (ID=2) ±90° 软件限位
- 0xA4 多圈位置闭环控制命令2（含速度限制）
- 100Hz 控制频率
- YOLOv8n-face 人脸检测（仅此模式）
- Tkinter 轻量界面（无视频预览，减少延迟）
"""

import sys
import os
import argparse
import struct
import time
import json
import re
import shlex
import subprocess
import threading
import queue
import logging
import random
import importlib.util
import inspect
import urllib.request
import urllib.error
import shutil
import tempfile
import tkinter as tk
from tkinter import scrolledtext, ttk
import serial
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def default_serial_port() -> str:
    port = os.environ.get("HEAD_SERIAL_PORT", "").strip()
    if port:
        return port
    return "COM6" if os.name == "nt" else "/dev/ttyUSB0"


def default_baudrate() -> int:
    try:
        return int(os.environ.get("HEAD_BAUDRATE", "115200"))
    except ValueError:
        return 115200


def default_camera_index() -> int:
    try:
        return int(os.environ.get("HEAD_CAMERA_INDEX", "0"))
    except ValueError:
        return 0


def default_camera_backend() -> str:
    backend = os.environ.get("HEAD_CAMERA_BACKEND", "auto").strip().lower()
    return backend if backend in ("auto", "opencv", "orbbec") else "auto"


def default_detector_backend() -> str:
    backend = os.environ.get("HEAD_DETECTOR_BACKEND", "yolo").strip().lower()
    return backend if backend in ("yolo", "bpu") else "yolo"


def default_camera_width() -> int:
    try:
        return int(os.environ.get("HEAD_CAMERA_WIDTH", "640"))
    except ValueError:
        return 640


def default_camera_height() -> int:
    try:
        return int(os.environ.get("HEAD_CAMERA_HEIGHT", "480"))
    except ValueError:
        return 480


def default_camera_fps() -> int:
    try:
        return int(os.environ.get("HEAD_CAMERA_FPS", "30"))
    except ValueError:
        return 30


def default_fov_x() -> float:
    try:
        return float(os.environ.get("HEAD_CAMERA_FOV_X", "90.0"))
    except ValueError:
        return 90.0


def default_fov_y() -> float:
    try:
        return float(os.environ.get("HEAD_CAMERA_FOV_Y", "65.0"))
    except ValueError:
        return 65.0


def default_yolo_imgsz() -> int:
    try:
        return int(os.environ.get("HEAD_YOLO_IMGSZ", "320"))
    except ValueError:
        return 320


def default_yolo_conf() -> float:
    try:
        return float(os.environ.get("HEAD_YOLO_CONF", "0.5"))
    except ValueError:
        return 0.5


def default_bpu_model_path() -> str:
    return os.environ.get(
        "HEAD_BPU_MODEL",
        str(Path.home() / "robot_head_bundle" / "robot_head_proto" / "bpu" / "yolov8-face_nashe_640x640_nv12.hbm"),
    )


def default_bpu_demo_script() -> str:
    return os.environ.get(
        "HEAD_BPU_DEMO_SCRIPT",
        "/app/pydev_demo/02_detection_sample/02_ultralytics_yolo11/ultralytics_yolo11.py",
    )


def default_bpu_face_filter_enable() -> bool:
    return os.environ.get("HEAD_BPU_FACE_FILTER_ENABLE", "0").strip() in ("1", "true", "True", "on", "ON")


def default_bpu_face_min_area_ratio() -> float:
    try:
        return float(os.environ.get("HEAD_BPU_FACE_MIN_AREA_RATIO", "0.0025"))
    except ValueError:
        return 0.0025


def default_bpu_face_max_area_ratio() -> float:
    try:
        return float(os.environ.get("HEAD_BPU_FACE_MAX_AREA_RATIO", "0.22"))
    except ValueError:
        return 0.22


def default_bpu_face_min_ar() -> float:
    try:
        return float(os.environ.get("HEAD_BPU_FACE_MIN_AR", "0.65"))
    except ValueError:
        return 0.65


def default_bpu_face_max_ar() -> float:
    try:
        return float(os.environ.get("HEAD_BPU_FACE_MAX_AR", "1.55"))
    except ValueError:
        return 1.55


def default_bpu_face_target_area_ratio() -> float:
    try:
        return float(os.environ.get("HEAD_BPU_FACE_TARGET_AREA_RATIO", "0.03"))
    except ValueError:
        return 0.03


def default_bpu_prefer_person_class() -> bool:
    return os.environ.get("HEAD_BPU_PREFER_PERSON_CLASS", "1").strip() in ("1", "true", "True", "on", "ON")


def default_preview_interval_ms() -> int:
    try:
        return max(30, int(os.environ.get("HEAD_PREVIEW_INTERVAL_MS", "100")))
    except ValueError:
        return 100


def default_headless_track() -> bool:
    return os.environ.get("HEAD_HEADLESS_TRACK", "0").strip() in ("1", "true", "True")


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BUNDLE_ROOT = PROJECT_ROOT.parent
RUNTIME_ROOT = (
    BUNDLE_ROOT / "runtime"
    if (BUNDLE_ROOT / "runtime").exists()
    else (PROJECT_ROOT / "runtime")
)
VOICE_COMMAND_CONFIG_PATH = Path(
    os.environ.get("VOICE_COMMAND_CONFIG", str(PROJECT_ROOT / "config" / "voice_command_map.json"))
)

SHERPA_BIN = os.environ.get(
    "SHERPA_BIN",
    str(RUNTIME_ROOT / "sherpa" / "bin" / "sherpa-onnx-vad-microphone-offline-asr"),
)
VAD_MODEL_PATH = os.environ.get(
    "VAD_MODEL_PATH",
    str(RUNTIME_ROOT / "models" / "vad" / "silero_vad.onnx"),
)
MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    str(RUNTIME_ROOT / "models" / "asr" / "model.int8.onnx"),
)
TOKENS_PATH = os.environ.get(
    "TOKENS_PATH",
    str(RUNTIME_ROOT / "models" / "asr" / "tokens.txt"),
)
VOICE_VAD_THRESHOLD = float(os.environ.get("VOICE_VAD_THRESHOLD", "0.4"))
VOICE_MIN_SPEECH_DURATION = float(os.environ.get("VOICE_MIN_SPEECH_DURATION", "0.25"))
VOICE_MIN_SILENCE_DURATION = float(os.environ.get("VOICE_MIN_SILENCE_DURATION", "0.5"))
VOICE_NUM_THREADS = int(os.environ.get("VOICE_NUM_THREADS", "2"))
VOICE_EXTRA_ARGS = os.environ.get("VOICE_EXTRA_ARGS", "").strip()
VOICE_DEBUG_RAW = os.environ.get("VOICE_DEBUG_RAW", "0").strip() in ("1", "true", "True")
DIFY_ENABLE = os.environ.get("DIFY_ENABLE", "0").strip() in ("1", "true", "True")
DIFY_API_BASE = os.environ.get("DIFY_API_BASE", "https://api.dify.ai/v1").rstrip("/")
DIFY_API_KEY = os.environ.get("DIFY_API_KEY", "").strip()
DIFY_USER_ID = os.environ.get("DIFY_USER_ID", "robot-head-001").strip() or "robot-head-001"
DIFY_TIMEOUT_SEC = float(os.environ.get("DIFY_TIMEOUT_SEC", "5.0"))
DIFY_CHAT_TIMEOUT_SEC = float(os.environ.get("DIFY_CHAT_TIMEOUT_SEC", str(DIFY_TIMEOUT_SEC)))
DIFY_CORRECT_TIMEOUT_SEC = float(os.environ.get("DIFY_CORRECT_TIMEOUT_SEC", "1.2"))
DIFY_CORRECT_ENABLE = os.environ.get("DIFY_CORRECT_ENABLE", "1").strip() in ("1", "true", "True")
DIFY_MIN_TEXT_LEN = int(os.environ.get("DIFY_MIN_TEXT_LEN", "2"))
DIFY_COOLDOWN_SEC = float(os.environ.get("DIFY_COOLDOWN_SEC", "1.0"))
DIFY_MIN_ZH_RATIO = float(os.environ.get("DIFY_MIN_ZH_RATIO", "0.25"))
DIFY_SKIP_LOG_INTERVAL_SEC = float(os.environ.get("DIFY_SKIP_LOG_INTERVAL_SEC", "2.0"))
TTS_ENABLE = os.environ.get("TTS_ENABLE", "0").strip() in ("1", "true", "True")
TTS_MAX_CHARS = int(os.environ.get("TTS_MAX_CHARS", "120"))
TTS_COOLDOWN_SEC = float(os.environ.get("TTS_COOLDOWN_SEC", "0.8"))
TTS_TIMEOUT_SEC = float(os.environ.get("TTS_TIMEOUT_SEC", "30.0"))
TTS_BACKEND = os.environ.get("TTS_BACKEND", "auto").strip().lower()
TTS_ESPEAK_SPEED = int(os.environ.get("TTS_ESPEAK_SPEED", "210"))
TTS_ESPEAK_VOICE = os.environ.get("TTS_ESPEAK_VOICE", "zh")
TTS_EDGE_VOICE = os.environ.get("TTS_EDGE_VOICE", "zh-CN-XiaoxiaoNeural").strip() or "zh-CN-XiaoxiaoNeural"

# ============================================================================
# 延迟追踪埋点
# ============================================================================
@dataclass
class TraceTiming:
    """一帧数据在 pipeline 中各节点的到达时间（秒）"""
    t_capture: float = 0.0       # 摄像头帧捕获时刻
    t_detect_done: float = 0.0   # YOLO 检测完成时刻
    t_queue_put: float = 0.0     # 写入队列时刻
    t_control_pick: float = 0.0  # 控制循环取出时刻
    t_serial_write_begin: float = 0.0  # 串口写开始时刻
    t_serial_write_end: float = 0.0    # 串口写结束时刻
    t_read_done: float = 0.0     # 电机响应读完时刻

    def summary(self) -> str:
        """返回延迟分析字符串"""
        delays = []
        if self.t_detect_done and self.t_capture:
            delays.append(f"cap→det={(self.t_detect_done-self.t_capture)*1000:.1f}ms")
        if self.t_queue_put and self.t_detect_done:
            delays.append(f"det→queue={(self.t_queue_put-self.t_detect_done)*1000:.1f}ms")
        if self.t_control_pick and self.t_queue_put:
            delays.append(f"queue→ctrl={(self.t_control_pick-self.t_queue_put)*1000:.1f}ms")
        if self.t_serial_write_end and self.t_control_pick:
            delays.append(f"ctrl→serial_end={(self.t_serial_write_end-self.t_control_pick)*1000:.1f}ms")
        if self.t_serial_write_end and self.t_serial_write_begin:
            delays.append(f"serial_write={(self.t_serial_write_end-self.t_serial_write_begin)*1000:.1f}ms")
        return " ".join(delays) if delays else "N/A"

# ============================================================================
# 全局线程锁（保护 tracking 标志位的跨线程访问）
# ============================================================================
track_lock = threading.Lock()

# ============================================================================
# MG 电机协议
# ============================================================================

FRAME_HEAD = 0x3E


def sum_checksum(data: bytes) -> int:
    return sum(data) & 0xFF


def build_frame(motor_id: int, cmd: int, payload: bytes = b"") -> bytes:
    """构建 MG 电机指令帧"""
    frame = struct.pack("BBBBB", FRAME_HEAD, cmd, motor_id, len(payload),
                        (FRAME_HEAD + cmd + motor_id + len(payload)) & 0xFF)
    if payload:
        frame += payload + struct.pack("B", sum_checksum(payload))
    return frame


def parse_response(raw: bytes) -> dict:
    """简单解析 MG 响应帧"""
    if len(raw) < 5:
        return {"valid": False}
    head, cmd, mid, length = struct.unpack("BBBB", raw[:4])
    if head != 0x83:
        return {"valid": False}
    return {"valid": True, "cmd": cmd, "mid": mid, "length": length}


# ============================================================================
# MG 电机类（多圈位置闭环 0xA4 模式）
# ============================================================================

class MGMotor:
    """MG 电机多圈位置闭环驱动（0xA4）"""

    def __init__(self, serial_obj, motor_id: int, name: str,
                 min_angle: float = -90.0, max_angle: float = 90.0):
        self.serial = serial_obj
        self.motor_id = motor_id
        self.name = name
        self.lock = threading.Lock()
        self._enabled = False
        self.verbose = False
        self.min_angle = min_angle   # 软件角度下限（度）
        self.max_angle = max_angle   # 软件角度上限（度）

    def _send(self, frame: bytes, wait: float = 0.05) -> tuple:
        """返回 (response_bytes, t_write_end, t_read_done)"""
        t_write_end = 0.0
        t_read_done = 0.0
        with self.lock:
            try:
                if self.serial is None or not self.serial.is_open:
                    return b"", 0.0, 0.0
                self.serial.write(frame)
                self.serial.flush()
                t_write_end = time.time()
                time.sleep(wait)
                try:
                    resp = self.serial.read(20)
                    t_read_done = time.time()
                    return resp, t_write_end, t_read_done
                except (serial.SerialException, ValueError):
                    return b"", t_write_end, 0.0
            except (serial.SerialException, ValueError, AttributeError, OSError):
                return b"", 0.0, 0.0

    def _send_noread(self, frame: bytes) -> float:
        """纯发送（不等 response），返回 flush 完成时刻"""
        with self.lock:
            try:
                if self.serial is None or not self.serial.is_open:
                    return 0.0
                self.serial.write(frame)
                self.serial.flush()
                return time.time()
            except (serial.SerialException, ValueError, AttributeError, OSError):
                return 0.0

    def clear_error(self):
        """清除错误 0x9B"""
        frame = build_frame(self.motor_id, 0x9B)
        self._send(frame, wait=0.3)

    def enable(self):
        """使能电机 0x88"""
        frame = build_frame(self.motor_id, 0x88)
        resp, _, _ = self._send(frame, wait=0.3)
        if parse_response(resp).get("valid") or len(resp) == 0:
            self._enabled = True

    def release_brake(self):
        """释放刹车 0x8C + 0x01"""
        frame = build_frame(self.motor_id, 0x8C, bytes([0x01]))
        self._send(frame, wait=0.2)

    def apply_brake(self):
        """抱死刹车 0x8C + 0x00"""
        frame = build_frame(self.motor_id, 0x8C, bytes([0x00]))
        self._send(frame, wait=0.2)

    def disable(self):
        """失能电机 0x80"""
        frame = build_frame(self.motor_id, 0x80)
        self._send(frame, wait=0.2)
        self._enabled = False

    def send_position(self, target_deg: float, max_speed_dps: float = 30.0):
        """
        发送绝对位置命令 0xA4（多圈位置闭环2，支持速度限制）
        :return: (t_write_end, t_read_done) or (0.0, 0.0) on error
        """
        try:
            # 软件限位：夹紧到 [min_angle, max_angle]
            clamped = max(self.min_angle, min(self.max_angle, target_deg))

            # angleControl: 单位 = 0.001°/LSB（小端序，8字节 int64）
            # 360000 ticks = 360°
            angle_ticks = int(clamped * 1000)
            # maxSpeed: 单位 = 0.001°/s/LSB（小端序，4字节 uint32）
            # 10°/s = 10000 ticks
            speed_ticks = int(max_speed_dps * 1000)

            # 帧数据：12字节（不含校验），build_frame 自动追加 DATA_SUM
            data = struct.pack("<q", angle_ticks)   # 8字节 int64 小端
            data += struct.pack("<I", speed_ticks)  # 4字节 uint32 小端

            frame = build_frame(self.motor_id, 0xA4, data)
            if self.verbose:
                print(f"[电机] {self.name} ID={self.motor_id} 0xA4 angle={target_deg:.2f}° speed={max_speed_dps:.1f}°/s frame={frame.hex()}", flush=True)
            t_write_end = self._send_noread(frame)
            return t_write_end, 0.0  # 不等 response，t_read_done=0
        except Exception:
            # 静默忽略发送错误，防止异常传播导致控制线程崩溃
            return 0.0, 0.0

    def stop(self):
        """停止电机 0x81"""
        frame = build_frame(self.motor_id, 0x81)
        self._send(frame, wait=0.05)


# ============================================================================
# 双云台控制（100Hz 循环）
# ============================================================================

class GimbalController:
    """
    双云台 100Hz 控制循环
    - 读取人脸偏移队列
    - 下发 0xA4 多圈位置闭环（含速度限制）
    - 支持手动模式
    - 软件角度限位：YAW ±90° / PITCH ±45°
    """

    def __init__(self, port: Optional[str] = None, baudrate: Optional[int] = None):
        self.port = port or default_serial_port()
        self.baudrate = int(baudrate if baudrate is not None else default_baudrate())
        self.serial = None
        self.pitch: MGMotor = None
        self.yaw: MGMotor = None

        self.running = False
        self._active = False  # 控制循环是否活跃，disconnect 时置 False
        self.control_thread: threading.Thread = None
        self.serial_reader_thread: threading.Thread = None
        self.lock = threading.Lock()
        self._control_wakeup = threading.Event()
        self._serial_reader_running = False

        # 控制参数
        self.tracking_enabled = False
        self.target_pitch = 0.0
        self.target_yaw = 0.0

        # 人脸偏移（由相机线程写入，控制线程读取）
        self.face_offset_queue: queue.Queue = queue.Queue(maxsize=1)
        self.latest_offset = (0.0, 0.0, True, None)  # (yaw, pitch, face_found, timing)

        # 平滑滤波
        self.smooth_yaw = 0.0
        self.smooth_pitch = 0.0
        self.yaw_smooth_factor = 0.95
        self.pitch_smooth_factor = 0.95

        # 上一帧是否检测到人脸（用于检测从无人脸到有人脸的跳变）
        self._prev_face_detected = True

        # 追边继续用：人脸消失前的方向（由相机线程同步）
        self._last_edge_direction = None  # 'left'/'right'/'up'/'down'/None


        # 死区
        self.dead_zone = 3.0  # 度，超过才动作
        self.yaw_dead_zone = 3.0
        self.pitch_dead_zone = 3.0
        self.dead_zone_exit_ratio = 0.6

        # 位置锁定（方案B）：人脸居中后锁定目标，防止电机微小修正导致振荡
        self._yaw_locked = False   # YAW 是否已锁定
        self._pitch_locked = False  # PITCH 是否已锁定
        self._yaw_hold_target = 0.0  # 锁定时的目标角度
        self._pitch_hold_target = 0.0  # 锁定时的目标角度
        self._yaw_deadzone_frames = 0  # YAW 连续在死区内的帧数
        self._pitch_deadzone_frames = 0  # PITCH 连续在死区内的帧数
        self._yaw_control_active = False
        self._pitch_control_active = False

        # 无人脸行为模式
        self.return_to_center = True   # 回中：无人脸时目标设为(0,0)
        self.hold_last_direction = True  # 追边：无人脸时保持最后方向

        # 最大速度（°/s）
        self.max_speed = 25.0  # 默认 25°/s（可调）

        # 控制频率（100Hz = 每10ms发一次指令）
        self.frequency = 100  # Hz
        self.period = 1.0 / self.frequency

        # 手动增量
        self.manual_increment = 2.0  # 度
        self._manual_pitch_delta = 0.0
        self._manual_yaw_delta = 0.0

        # 无人脸计数（用于清零滤波器）
        self._no_face_count = 0

        # 绝对目标角度（0xA3 模式用）
        self._yaw_target = 0.0
        self._pitch_target = 0.0
        self._last_sent_yaw_target = None
        self._last_sent_pitch_target = None
        self._send_epsilon = 0.5
        self.max_send_rate_hz = 25.0
        self._min_send_interval = 1.0 / self.max_send_rate_hz
        self._last_send_time = 0.0
        self.inter_frame_delay = 0.003
        self.verbose_control = os.environ.get("HEAD_CONTROL_VERBOSE", "0").strip() in ("1", "true", "True", "on", "ON")
        self.ctrl_log_interval = 1.0
        self._last_ctrl_log_ts = 0.0
        self._script_motion_active = False

        # 发送/节流统计（按秒打印后清零）
        self._stats_sent = 0
        self._stats_queue_replaced = 0
        self._stats_skip_no_change = 0
        self._stats_skip_rate_limit = 0
        self._stats_serial_drained_bytes = 0
        self._stats_pitch_write_ok = 0
        self._stats_yaw_write_ok = 0
        self._stats_pitch_write_fail = 0
        self._stats_yaw_write_fail = 0
        self._stats_yaw_enter = 0
        self._stats_yaw_exit = 0
        self._stats_pitch_enter = 0
        self._stats_pitch_exit = 0

    # ── 串口初始化 ──────────────────────────────────────────────────────────

    def connect(self) -> bool:
        try:
            self.serial = serial.Serial(
                self.port, self.baudrate,
                bytesize=8, parity='N', stopbits=1,
                timeout=0.02
            )
            self.pitch = MGMotor(self.serial, 1, "PITCH",
                                  min_angle=-45.0, max_angle=45.0)   # ±45°
            self.yaw = MGMotor(self.serial, 2, "YAW",
                                  min_angle=-90.0, max_angle=90.0)   # ±90°
            return True
        except Exception as e:
            print(f"[错误] 串口连接失败: {e}")
            return False

    def disconnect(self):
        with self.lock:
            if self.serial and self.serial.is_open:
                self._active = False  # 立即停止控制循环发送命令
                self.stop_all()
                self._stop_serial_reader()
                # 先抱死刹车，再失能
                try:
                    if self.pitch:
                        self.pitch.apply_brake()
                except Exception:
                    pass
                try:
                    if self.yaw:
                        self.yaw.apply_brake()
                except Exception:
                    pass
                time.sleep(0.2)
                try:
                    if self.pitch:
                        self.pitch.disable()
                except Exception:
                    pass
                try:
                    if self.yaw:
                        self.yaw.disable()
                except Exception:
                    pass
                time.sleep(0.3)
                try:
                    self.serial.close()
                except Exception:
                    pass

    def initialize_motors(self) -> bool:
        """完整初始化流程：清错误→使能→释放刹车"""
        if not self.pitch or not self.yaw:
            return False
        try:
            self.pitch.clear_error()
            self.yaw.clear_error()
            time.sleep(0.15)
            self.pitch.enable()
            self.yaw.enable()
            time.sleep(0.15)
            self.pitch.release_brake()
            self.yaw.release_brake()
            return True
        except Exception as e:
            print(f"[错误] 电机初始化失败: {e}")
            return False

    # ── 100Hz 控制循环 ──────────────────────────────────────────────────────

    def _drain_serial_input(self):
        """非阻塞清空串口接收缓冲，避免回包堆积。"""

        try:
            if self.serial is None or not self.serial.is_open:
                return
            waiting = getattr(self.serial, "in_waiting", 0)
            if waiting and waiting > 0:
                self.serial.read(waiting)
                self._stats_serial_drained_bytes += waiting
        except Exception:
            pass

    def _serial_reader_loop(self):
        """独立清空串口回包，避免输入缓冲区堆积。"""
        while self._serial_reader_running:
            self._drain_serial_input()
            time.sleep(0.005)

    def _start_serial_reader(self):
        if self.serial_reader_thread and self.serial_reader_thread.is_alive():
            return
        self._serial_reader_running = True
        self.serial_reader_thread = threading.Thread(target=self._serial_reader_loop, daemon=True)
        self.serial_reader_thread.start()

    def _stop_serial_reader(self):
        self._serial_reader_running = False

    def _has_meaningful_target_change(self) -> bool:
        if self._last_sent_yaw_target is None or self._last_sent_pitch_target is None:
            return True
        return (
            abs(self._yaw_target - self._last_sent_yaw_target) >= self._send_epsilon
            or abs(self._pitch_target - self._last_sent_pitch_target) >= self._send_epsilon
        )

    def _yaw_target_changed(self) -> bool:
        if self._last_sent_yaw_target is None:
            return True
        return abs(self._yaw_target - self._last_sent_yaw_target) >= self._send_epsilon

    def _pitch_target_changed(self) -> bool:
        if self._last_sent_pitch_target is None:
            return True
        return abs(self._pitch_target - self._last_sent_pitch_target) >= self._send_epsilon

    def _soft_zone_error(self, value: float, threshold: float) -> float:
        magnitude = abs(value) - threshold
        if magnitude <= 0:
            return 0.0
        return math.copysign(magnitude, value)

    def _format_control_stats(self) -> str:
        return (
            f"sent={self._stats_sent}/s "
            f"yaw_state={int(self._yaw_control_active)} enter={self._stats_yaw_enter}/s exit={self._stats_yaw_exit}/s "
            f"pitch_state={int(self._pitch_control_active)} enter={self._stats_pitch_enter}/s exit={self._stats_pitch_exit}/s "
            f"skip_same={self._stats_skip_no_change}/s "
            f"queue_replace={self._stats_queue_replaced}/s "
            f"rx_drain={self._stats_serial_drained_bytes}B/s"
        )

    def _reset_control_stats(self):
        self._stats_sent = 0
        self._stats_queue_replaced = 0
        self._stats_skip_no_change = 0
        self._stats_skip_rate_limit = 0
        self._stats_serial_drained_bytes = 0
        self._stats_pitch_write_ok = 0
        self._stats_yaw_write_ok = 0
        self._stats_pitch_write_fail = 0
        self._stats_yaw_write_fail = 0
        self._stats_yaw_enter = 0
        self._stats_yaw_exit = 0
        self._stats_pitch_enter = 0
        self._stats_pitch_exit = 0

    def start(self):
        """启动 100Hz 控制循环"""
        if self.running:
            return
        self.running = True
        self._active = True
        self._last_send_time = 0.0
        self._control_wakeup.clear()
        self._reset_control_stats()
        self._start_serial_reader()
        self.control_thread = threading.Thread(target=self._control_loop, daemon=True)
        self.control_thread.start()
        print(f"[控制器] 控制线程已启动: event-driven, max_send_rate={self.max_send_rate_hz:.1f}Hz, send_epsilon={self._send_epsilon:.2f}°")
        print(f"[控制器] 100Hz 控制循环已启动")

    def stop(self):
        """停止控制循环（非阻塞）"""
        self.running = False
        self._control_wakeup.set()
        self._stop_serial_reader()
        print(f"[控制器] 控制线程停止请求已发送")
        # 不等待线程结束（daemon线程，进程退出时自动终止）
        print(f"[控制器] 控制循环已请求停止")

    def _control_loop(self):
        """
        100Hz 主循环：
        - 读取人脸偏移（只读最新，丢弃旧数据）
        - 偏移 > 1.5° 死区时才发 1 次增量指令
        - 发完指令后同步等待电机到位（不连发！）
        - 偏移在死区内：不动
        - 手动控制优先级最高
        """
        DEAD_ZONE = self.dead_zone  # 度，死区
        YAW_DEAD_ZONE = self.yaw_dead_zone
        PITCH_DEAD_ZONE = self.pitch_dead_zone
        YAW_EXIT_DEAD_ZONE = YAW_DEAD_ZONE * self.dead_zone_exit_ratio
        PITCH_EXIT_DEAD_ZONE = PITCH_DEAD_ZONE * self.dead_zone_exit_ratio
        self._last_ctrl_log_ts = 0.0

        while self.running:
            try:
                self._control_wakeup.wait(timeout=0.005)
                self._control_wakeup.clear()
                # 线程安全读取 tracking 标志
                with track_lock:
                    current_tracking = self.tracking_enabled

                # 读取最新人脸偏移（只保留最新一帧）
                got_new_offset = False
                try:
                    while True:
                        self.latest_offset = self.face_offset_queue.get_nowait()
                        got_new_offset = True
                except queue.Empty:
                    pass

                yaw_offset, pitch_offset, face_detected, timing = self.latest_offset

                # [埋点] t_control_pick：控制循环取出队列时刻
                if timing is not None:
                    timing.t_control_pick = time.time()

                # ── 手动模式（优先级最高）：累加目标角度 ───────────────
                manual_changed = False
                if self._manual_pitch_delta != 0:
                    self._pitch_target += self._manual_pitch_delta
                    self._manual_pitch_delta = 0
                    manual_changed = True

                if self._manual_yaw_delta != 0:
                    self._yaw_target += self._manual_yaw_delta
                    self._manual_yaw_delta = 0
                    manual_changed = True

                # ── 自动模式：跟踪人脸，电机旋转方向与人脸偏移相反 ───────────
                if self._script_motion_active:
                    self._prev_face_detected = face_detected
                    continue

                if current_tracking and not manual_changed:
                    if face_detected:
                        # 人脸从丢失跳变到重新检测到时：立即用当前值刷新，解除锁定
                        if not self._prev_face_detected:
                            self.smooth_yaw = yaw_offset
                            self.smooth_pitch = pitch_offset
                            self._yaw_locked = False
                            self._pitch_locked = False
                            self._yaw_deadzone_frames = 0
                            self._pitch_deadzone_frames = 0
                        else:
                            if abs(yaw_offset) > 0.1:
                                if not self._yaw_locked:
                                    self.smooth_yaw = self.smooth_yaw * (1 - self.yaw_smooth_factor) + yaw_offset * self.yaw_smooth_factor
                            else:
                                self.smooth_yaw *= (1.0 - self.yaw_smooth_factor * 0.5)
                            if abs(pitch_offset) > 0.1:
                                if not self._pitch_locked:
                                    self.smooth_pitch = self.smooth_pitch * (1 - self.pitch_smooth_factor) + pitch_offset * self.pitch_smooth_factor
                            else:
                                self.smooth_pitch *= (1.0 - self.pitch_smooth_factor * 0.5)

                        # ── 方案B：位置锁定（连续N帧在死区内才锁定）──────────────
                        DEADZONE_LOCK_FRAMES = 5

                        # YAW
                        yaw_prev_active = self._yaw_control_active
                        yaw_abs = abs(self.smooth_yaw)
                        if self._yaw_control_active:
                            yaw_should_control = yaw_abs > YAW_EXIT_DEAD_ZONE
                            yaw_threshold = YAW_EXIT_DEAD_ZONE
                        else:
                            yaw_should_control = yaw_abs > YAW_DEAD_ZONE
                            yaw_threshold = YAW_DEAD_ZONE

                        if yaw_should_control:
                            self._yaw_control_active = True
                            if not yaw_prev_active:
                                self._stats_yaw_enter += 1
                            self._yaw_target = -self._soft_zone_error(self.smooth_yaw, yaw_threshold)
                            self._yaw_locked = False
                            self._yaw_deadzone_frames = 0
                        else:
                            self._yaw_control_active = False
                            if yaw_prev_active:
                                self._stats_yaw_exit += 1
                            # YAW 不再做“进死区后锁死目标”，只做轻微衰减，避免长时间卡在小角度。
                            self._yaw_locked = False
                            self._yaw_deadzone_frames = 0
                            self._yaw_target *= 0.85
                            if abs(self._yaw_target) < 0.02:
                                self._yaw_target = 0.0

                        # PITCH
                        pitch_prev_active = self._pitch_control_active
                        pitch_abs = abs(self.smooth_pitch)
                        if self._pitch_control_active:
                            pitch_should_control = pitch_abs > PITCH_EXIT_DEAD_ZONE
                            pitch_threshold = PITCH_EXIT_DEAD_ZONE
                        else:
                            pitch_should_control = pitch_abs > PITCH_DEAD_ZONE
                            pitch_threshold = PITCH_DEAD_ZONE

                        if pitch_should_control:
                            self._pitch_control_active = True
                            if not pitch_prev_active:
                                self._stats_pitch_enter += 1
                            self._pitch_target = self._soft_zone_error(self.smooth_pitch, pitch_threshold)
                            self._pitch_locked = False
                            self._pitch_deadzone_frames = 0
                        else:
                            self._pitch_control_active = False
                            if pitch_prev_active:
                                self._stats_pitch_exit += 1
                            # PITCH 也不再做“进死区后锁死目标”，避免长时间卡在 -0.25/0.00 一类小角度。
                            self._pitch_locked = False
                            self._pitch_deadzone_frames = 0
                            self._pitch_target *= 0.85
                            if abs(self._pitch_target) < 0.02:
                                self._pitch_target = 0.0
                    else:
                        # 无人脸：冻结平滑值（防止残留偏移污染追边继续目标）
                        self.smooth_yaw *= 0.9
                        self.smooth_pitch *= 0.9

                # ── 无人脸行为 ───────────────────────────────────────────
                if not face_detected:
                    if self.return_to_center:
                        # 回中：目标设为(0, 0)
                        self._yaw_target = 0.0
                        self._pitch_target = 0.0
                        self._yaw_locked = False
                        self._pitch_locked = False
                        self._yaw_control_active = False
                        self._pitch_control_active = False
                    elif self.hold_last_direction:
                        # 追边：立即锁定目标，防止衰减
                        if not self._yaw_locked:
                            self._yaw_hold_target = self._yaw_target
                            self._yaw_locked = True
                        if not self._pitch_locked:
                            self._pitch_hold_target = self._pitch_target
                            self._pitch_locked = True
                        self._yaw_target = self._yaw_hold_target
                        self._pitch_target = self._pitch_hold_target

                # ── 发送 0xA4 绝对位置命令（每帧都发，电机自动覆盖旧目标）─
                # 仅在控制器活跃时发送（disconnect 后 _active=False）
                if self._active:
                    # [埋点] t_serial_write_begin：串口写开始（flush 完成的精确时刻）
                    now = time.time()
                    if not (got_new_offset or manual_changed):
                        self._prev_face_detected = face_detected
                        continue
                    if not self._has_meaningful_target_change():
                        self._stats_skip_no_change += 1
                        self._prev_face_detected = face_detected
                        continue
                    if now - self._last_send_time < self._min_send_interval:
                        self._stats_skip_rate_limit += 1
                        self._prev_face_detected = face_detected
                        continue
                    t_serial_write_begin = now
                    t_write_end = 0.0
                    t_read_done = 0.0
                    yaw_changed = self._yaw_target_changed()
                    pitch_changed = self._pitch_target_changed()
                    sent_any_axis = False

                    # 优先发 yaw，避免它长期处在第二帧位置。
                    if self.yaw and yaw_changed:
                        t_we, t_rd = self.yaw.send_position(self._yaw_target, self.max_speed)
                        if t_we > 0:
                            self._stats_yaw_write_ok += 1
                            sent_any_axis = True
                        else:
                            self._stats_yaw_write_fail += 1
                        if t_we > t_write_end:
                            t_write_end = t_we
                        if t_rd > t_read_done:
                            t_read_done = t_rd
                        if self.pitch and pitch_changed:
                            time.sleep(self.inter_frame_delay)

                    if self.pitch and pitch_changed:
                        t_we, t_rd = self.pitch.send_position(-self._pitch_target, self.max_speed)
                        if t_we > 0:
                            self._stats_pitch_write_ok += 1
                            sent_any_axis = True
                        else:
                            self._stats_pitch_write_fail += 1
                        if t_we > t_write_end:
                            t_write_end = t_we
                        if t_rd > t_read_done:
                            t_read_done = t_rd

                    if not sent_any_axis:
                        self._stats_skip_no_change += 1
                        self._prev_face_detected = face_detected
                        continue
                    # [埋点] 记录串口时序
                    if timing is not None:
                        timing.t_serial_write_begin = t_serial_write_begin  # 写开始（墙上时间）
                        timing.t_serial_write_end = t_write_end              # 写完成（flush done）
                        timing.t_read_done = t_read_done

                # ── [CTRL] 日志：仅在 tracking=True 且有人脸数据时打印 ─────
                    self._last_send_time = now
                    self._last_sent_yaw_target = self._yaw_target
                    self._last_sent_pitch_target = self._pitch_target
                    self._stats_sent += 1

                # ── 控制日志：仅 verbose 模式 + 节流输出 ──────────────────
                now = time.time()
                if self.verbose_control and (now - self._last_ctrl_log_ts) >= self.ctrl_log_interval:
                    timing_str = timing.summary() if timing else "N/A"
                    print(
                        f"[控制] face yaw={yaw_offset:.2f} pitch={pitch_offset:.2f} "
                        f"-> target yaw={self._yaw_target:.2f} pitch={self._pitch_target:.2f} | {timing_str}",
                        flush=True,
                    )
                    print(
                        f"[控制-边界] active={self._active} tracking={current_tracking} "
                        f"smooth=({self.smooth_yaw:.2f},{self.smooth_pitch:.2f}) "
                        f"target=({self._yaw_target:.2f},{self._pitch_target:.2f}) "
                        f"enter=({YAW_DEAD_ZONE:.2f},{PITCH_DEAD_ZONE:.2f}) "
                        f"exit=({YAW_EXIT_DEAD_ZONE:.2f},{PITCH_EXIT_DEAD_ZONE:.2f}) "
                        f"eps={self._send_epsilon:.2f} {self._format_control_stats()}",
                        flush=True,
                    )
                    self._reset_control_stats()
                    self._last_ctrl_log_ts = now

                # 固定周期（100Hz）

                # 记录本帧人脸检测状态，供下一帧判断跳变
                self._prev_face_detected = face_detected

            except Exception as e:
                print(f"[控制-错误] 控制循环异常: {e}", flush=True)
                import traceback
                traceback.print_exc()
                time.sleep(0.1)

    # ── 手动控制 ──────────────────────────────────────────────────────────

    def set_manual_increment(self, deg: float):
        self.manual_increment = deg

    def queue_manual_delta(self, pitch_delta: float = 0.0, yaw_delta: float = 0.0):
        """排队一次手动角度增量，由控制线程统一消费。"""
        if pitch_delta != 0.0:
            self._manual_pitch_delta += pitch_delta
        if yaw_delta != 0.0:
            self._manual_yaw_delta += yaw_delta
        self._control_wakeup.set()

    def get_target_pose(self) -> tuple:
        """获取当前软件目标姿态。"""
        with self.lock:
            return self._pitch_target, self._yaw_target

    def set_script_motion_active(self, active: bool):
        with self.lock:
            self._script_motion_active = active
        self._control_wakeup.set()

    def move_to_pose(self, pitch_target: float = None, yaw_target: float = None):
        """直接发送绝对姿态，绕过跟踪发送阈值，供行为动作使用。"""
        if not self._active:
            return False

        with self.lock:
            if pitch_target is None:
                pitch_target = self._pitch_target
            if yaw_target is None:
                yaw_target = self._yaw_target

            pitch_target = max(-45.0, min(45.0, float(pitch_target)))
            yaw_target = max(-90.0, min(90.0, float(yaw_target)))

            self._pitch_target = pitch_target
            self._yaw_target = yaw_target
            self._manual_pitch_delta = 0.0
            self._manual_yaw_delta = 0.0

        sent_any_axis = False
        if self.yaw:
            t_we, _ = self.yaw.send_position(self._yaw_target, self.max_speed)
            if t_we > 0:
                self._stats_yaw_write_ok += 1
                sent_any_axis = True
            else:
                self._stats_yaw_write_fail += 1

        if self.pitch:
            if self.yaw:
                time.sleep(self.inter_frame_delay)
            t_we, _ = self.pitch.send_position(-self._pitch_target, self.max_speed)
            if t_we > 0:
                self._stats_pitch_write_ok += 1
                sent_any_axis = True
            else:
                self._stats_pitch_write_fail += 1

        if sent_any_axis:
            now = time.time()
            self._last_send_time = now
            self._last_sent_yaw_target = self._yaw_target
            self._last_sent_pitch_target = self._pitch_target
            self._stats_sent += 1
        return sent_any_axis

    def move_pitch_up(self):
        self.queue_manual_delta(pitch_delta=self.manual_increment)

    def move_pitch_down(self):
        self.queue_manual_delta(pitch_delta=-self.manual_increment)

    def move_yaw_left(self):
        self.queue_manual_delta(yaw_delta=-self.manual_increment)

    def move_yaw_right(self):
        self.queue_manual_delta(yaw_delta=self.manual_increment)

    def stop_all(self):
        """立即停止所有电机"""
        try:
            if self.pitch:
                self.pitch.stop()
        except Exception:
            pass
        try:
            if self.yaw:
                self.yaw.stop()
        except Exception:
            pass

    def emergency_stop(self):
        """紧急停止：先停机，再抱闸，最后失能。"""
        self._script_motion_active = False
        self._control_wakeup.set()
        self.stop_all()
        time.sleep(0.05)
        try:
            if self.pitch:
                self.pitch.apply_brake()
        except Exception:
            pass
        try:
            if self.yaw:
                self.yaw.apply_brake()
        except Exception:
            pass
        time.sleep(0.05)
        try:
            if self.pitch:
                self.pitch.disable()
        except Exception:
            pass
        try:
            if self.yaw:
                self.yaw.disable()
        except Exception:
            pass

    def go_home(self):
        """回到软件零点，并清理当前跟踪/手动残留目标。"""
        with track_lock:
            self.smooth_yaw = 0.0
            self.smooth_pitch = 0.0
            self.latest_offset = (0.0, 0.0, True, None)
            self._prev_face_detected = True
            self._no_face_count = 0
            self._yaw_target = 0.0
            self._pitch_target = 0.0
            self._manual_pitch_delta = 0.0
            self._manual_yaw_delta = 0.0
            self._yaw_locked = False
            self._pitch_locked = False
            self._yaw_control_active = False
            self._pitch_control_active = False
            self._last_sent_yaw_target = None
            self._last_sent_pitch_target = None
        self._control_wakeup.set()

    def set_face_offset(self, yaw, pitch, face_found=True, last_edge_direction=None, timing=None):
        """写入人脸偏移，含 face_found 标记及消失方向"""
        self._last_edge_direction = last_edge_direction  # 同步方向
        try:
            if self.face_offset_queue.full():
                try:
                    self.face_offset_queue.get_nowait()
                    self._stats_queue_replaced += 1
                except queue.Empty:
                    pass
            self.face_offset_queue.put_nowait((yaw, pitch, face_found, timing))
        except queue.Full:
            pass
        self._control_wakeup.set()

    def set_no_face_behavior(self, return_center: bool, hold_edge: bool):
        """设置无人脸时的行为模式"""
        self.return_to_center = return_center
        self.hold_last_direction = hold_edge

    def set_tracking(self, enabled: bool):
        with track_lock:
            self.tracking_enabled = enabled
            if not enabled:
                # 关闭跟踪时清零偏移
                self.smooth_yaw = 0.0
                self.smooth_pitch = 0.0
                self._yaw_target = 0.0
                self._pitch_target = 0.0
                self.latest_offset = (0.0, 0.0, True, None)
                self._prev_face_detected = True  # 重置，跳变检测从 True 开始
                self._no_face_count = 0
                self._yaw_locked = False
                self._pitch_locked = False
                self._yaw_control_active = False
                self._pitch_control_active = False
                self._last_sent_yaw_target = None
                self._last_sent_pitch_target = None
                self.stop_all()
            else:
                # 启动跟踪时重置目标
                self._yaw_target = 0.0
                self._pitch_target = 0.0
                self._no_face_count = 0
                self._yaw_locked = False
                self._pitch_locked = False
                self._yaw_control_active = False
                self._pitch_control_active = False
                self._last_sent_yaw_target = None
                self._last_sent_pitch_target = None

        self._control_wakeup.set()

    def get_status(self) -> dict:
        """获取状态（供 UI 调用）"""
        with track_lock:
            tracking = self.tracking_enabled
        return {
            "tracking": tracking,
            "smooth_yaw": round(self.smooth_yaw, 2),
            "smooth_pitch": round(self.smooth_pitch, 2),
            "enabled": self.pitch._enabled if self.pitch else False,
        }


# ============================================================================
# 相机线程（人脸检测）
# ============================================================================

# YOLOv8 检测（必需）
YOLO_AVAILABLE = False
try:
    import cv2          # 仅用于 VideoCapture 相机读取
    import numpy as np
except ImportError:
    print("[错误] OpenCV 未安装（pip install opencv-python）")
    sys.exit(1)

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
    print("[信息] Ultralytics YOLOv8 已安装")
except ImportError:
    print("[提示] YOLOv8 未安装（pip install ultralytics），仅可尝试 BPU 检测后端")

ORBBEC_AVAILABLE = False
try:
    from pyorbbecsdk import Config as OBConfig
    from pyorbbecsdk import OBFormat, OBSensorType, Pipeline
    ORBBEC_AVAILABLE = True
    print("[信息] pyorbbecsdk 已安装，可使用 Orbbec RGB 输入")
except Exception:
    pass


class CameraThread(threading.Thread):
    """相机捕获 + 人脸检测线程（稳定版）"""

    def __init__(
        self,
        camera_index: int = 0,
        controller: GimbalController = None,
        camera_backend: str = "auto",
        detector_backend: str = "yolo",
        yolo_model_path: Optional[str] = None,
        bpu_model_path: Optional[str] = None,
        bpu_demo_script: Optional[str] = None,
        frame_width: Optional[int] = None,
        frame_height: Optional[int] = None,
        frame_fps: Optional[int] = None,
        fov_x: Optional[float] = None,
        fov_y: Optional[float] = None,
        yolo_imgsz: Optional[int] = None,
        yolo_conf: Optional[float] = None,
    ):
        super().__init__(daemon=True)
        self.camera_index = camera_index
        self.controller = controller
        self.camera_backend = (camera_backend or "auto").lower()
        self.detector_backend = (detector_backend or default_detector_backend()).lower()
        self.yolo_model_path = yolo_model_path
        self.bpu_model_path = bpu_model_path or default_bpu_model_path()
        self.bpu_demo_script = bpu_demo_script or default_bpu_demo_script()
        self.frame_width = int(frame_width if frame_width is not None else default_camera_width())
        self.frame_height = int(frame_height if frame_height is not None else default_camera_height())
        self.frame_fps = int(frame_fps if frame_fps is not None else default_camera_fps())
        self.fov_x = float(fov_x if fov_x is not None else default_fov_x())
        self.fov_y = float(fov_y if fov_y is not None else default_fov_y())
        self.yolo_imgsz = int(yolo_imgsz if yolo_imgsz is not None else default_yolo_imgsz())
        self.yolo_conf = float(yolo_conf if yolo_conf is not None else default_yolo_conf())
        self.running = False
        self.cap = None
        self.ob_pipeline = None
        self.ob_config = None
        self._use_orbbec = False
        self.latest_frame = None
        self.face_found = False
        self.face_yaw = 0.0
        self.face_pitch = 0.0
        self._last_valid_yaw = 0.0   # 无人脸时保持最后方向
        self._last_valid_pitch = 0.0
        self._smooth_cx = None   # 平滑后的人脸中心 X
        self._smooth_cy = None   # 平滑后的人脸中心 Y
        self._face_smooth_factor = 0.5   # 坐标平滑系数（越小越平滑）
        self.frame_lock = threading.Lock()
        self.yolo_model = None
        self.bpu_model = None
        self.bpu_detector = None
        self.bpu_detector_flavor = ""
        self._bpu_ready = False
        self._bpu_logged_unavailable = False
        self._bpu_method_list_logged = False
        self._bpu_forward_shape_logged = False
        self._bpu_raw_stats_logged = False
        self._bpu_stage_error_logged = False
        self.last_detection_time = 0
        self.no_face_count = 0
        self._last_edge_direction = None  # 'left'/'right'/'up'/'down'/None，人消失前的方向
        self._last_read_fail_log_ts = 0.0
        self._orbbec_fail_count = 0
        self._last_orbbec_err_log_ts = 0.0
        self._last_orbbec_err = ""
        self.bpu_face_filter_enable = bool(default_bpu_face_filter_enable())
        self.bpu_face_min_area_ratio = float(default_bpu_face_min_area_ratio())
        self.bpu_face_max_area_ratio = float(default_bpu_face_max_area_ratio())
        self.bpu_face_min_ar = float(default_bpu_face_min_ar())
        self.bpu_face_max_ar = float(default_bpu_face_max_ar())
        self.bpu_face_target_area_ratio = float(default_bpu_face_target_area_ratio())
        self.bpu_prefer_person_class = bool(default_bpu_prefer_person_class())
        # 轻量性能统计（1s 窗口）
        self._fps_window_start = time.time()
        self._fps_capture_count = 0
        self._fps_detect_count = 0
        self._capture_fps = 0.0
        self._detect_fps = 0.0

    def _init_detector(self):
        """初始化检测后端（默认 YOLO，可切换 BPU）"""
        if self.detector_backend == "bpu":
            self._init_bpu_detector()
            if self._bpu_ready:
                return
            # BPU 暂未就绪时安全回退 YOLO，确保老流程可用
            print("[BPU] 回退到 YOLO 后端")
            self.detector_backend = "yolo"

        self._init_yolo_detector()

    def _init_yolo_detector(self):
        if not YOLO_AVAILABLE:
            print("[错误] 当前环境缺少 ultralytics，无法使用 YOLO 检测后端")
            self.yolo_model = None
            return
        default_model_path = PROJECT_ROOT / "models" / "yolov8-face.pt"
        model_path = self.yolo_model_path or os.environ.get("YOLO_FACE_MODEL", str(default_model_path))
        if not os.path.exists(model_path):
            print(f"[错误] YOLO 模型文件不存在: {model_path}")
            print(f"[错误] 请将 yolov8-face.pt 放入 models/ 目录，或通过 --yolo-model 指定")
            self.yolo_model = None
            return
        print(f"[YOLO] 加载 YOLOv8n 人脸模型: {model_path}")
        self.yolo_model = YOLO(model_path)
        print("[YOLO] YOLOv8 人脸模型加载完成")

    def _init_bpu_detector(self):
        """初始化 BPU 检测器（优先使用 Model Zoo，旧 pydev demo 作为兜底）"""
        if self._init_model_zoo_bpu_detector():
            return
        self._init_legacy_bpu_detector()

    def _init_model_zoo_bpu_detector(self) -> bool:
        """初始化 RDK Model Zoo 的 Ultralytics YOLO 检测器。"""
        try:
            if not os.path.exists(self.bpu_model_path):
                print(f"[BPU] 模型不存在: {self.bpu_model_path}")
                return False

            model_zoo_dir = Path(
                os.environ.get("HEAD_BPU_MODEL_ZOO_DIR", str(PROJECT_ROOT / "ultralytics_yolo"))
            ).resolve()
            if not model_zoo_dir.exists():
                return False
            if str(model_zoo_dir) not in sys.path:
                sys.path.insert(0, str(model_zoo_dir))

            from py.models.ultralytics_YOLO_Detect import Ultralytics_YOLO_Detect  # type: ignore

            self.bpu_detector = Ultralytics_YOLO_Detect(
                model_path=self.bpu_model_path,
                classes_num=int(os.environ.get("HEAD_BPU_CLASSES_NUM", "1")),
                nms_thres=float(os.environ.get("HEAD_BPU_NMS_THRES", "0.7")),
                score_thres=float(self.yolo_conf),
                reg=int(os.environ.get("HEAD_BPU_REG", "16")),
                strides=[int(x.strip()) for x in os.environ.get("HEAD_BPU_STRIDES", "8,16,32").split(",") if x.strip()],
            )
            self.bpu_detector_flavor = "model_zoo"
            self._bpu_ready = True
            print(f"[BPU] Model Zoo 检测后端已就绪: {self.bpu_model_path}")
            print(f"[BPU] Model Zoo 目录: {model_zoo_dir}")
            print(
                "[BPU] 人脸筛选参数: "
                f"enable={int(self.bpu_face_filter_enable)} "
                f"prefer_person={int(self.bpu_prefer_person_class)} "
                f"ar=[{self.bpu_face_min_ar:.2f},{self.bpu_face_max_ar:.2f}] "
                f"area=[{self.bpu_face_min_area_ratio:.4f},{self.bpu_face_max_area_ratio:.4f}] "
                f"target={self.bpu_face_target_area_ratio:.4f}"
            )
            self._log_bpu_methods_once()
            return True
        except Exception as exc:
            print(f"[BPU] Model Zoo 初始化失败，尝试旧 demo: {exc}")
            self.bpu_detector = None
            self.bpu_detector_flavor = ""
            self._bpu_ready = False
            return False

    def _init_legacy_bpu_detector(self):
        """初始化旧版 pydev demo 的 YoloV11 类。"""
        try:
            import hbm_runtime  # type: ignore
            if not os.path.exists(self.bpu_model_path):
                print(f"[BPU] 模型不存在: {self.bpu_model_path}")
                return

            self.bpu_model = hbm_runtime
            if not os.path.exists(self.bpu_demo_script):
                print(f"[BPU] 未找到官方脚本: {self.bpu_demo_script}")
                return

            demo_script_path = Path(self.bpu_demo_script).resolve()
            demo_dir = demo_script_path.parent
            # 官方 pydev_demo 脚本依赖 `utils.*`，需要把 pydev_demo 根目录加入 sys.path。
            # 目录层级：.../pydev_demo/02_detection_sample/02_ultralytics_yolo11/ultralytics_yolo11.py
            demo_root = demo_dir.parent.parent
            for p in (str(demo_root), str(demo_dir)):
                if p not in sys.path:
                    sys.path.insert(0, p)

            spec = importlib.util.spec_from_file_location("hobot_yolo11_demo", self.bpu_demo_script)
            if spec is None or spec.loader is None:
                print(f"[BPU] 无法加载脚本: {self.bpu_demo_script}")
                return
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            YoloV11 = getattr(module, "YoloV11", None)
            if YoloV11 is None:
                print("[BPU] 官方脚本中未找到 YoloV11 类")
                return

            opt = argparse.Namespace(
                model_path=self.bpu_model_path,
                score_thres=float(self.yolo_conf),
                nms_thres=0.45,
                reg=16,
                label_file=None,
                priority=0,
                bpu_cores=[0],
            )
            self.bpu_detector = YoloV11(opt)
            self.bpu_detector_flavor = "legacy_yolo11"
            self._bpu_ready = True
            print(f"[BPU] 检测后端已就绪: {self.bpu_model_path}")
            print(
                "[BPU] 人脸筛选参数: "
                f"enable={int(self.bpu_face_filter_enable)} "
                f"prefer_person={int(self.bpu_prefer_person_class)} "
                f"ar=[{self.bpu_face_min_ar:.2f},{self.bpu_face_max_ar:.2f}] "
                f"area=[{self.bpu_face_min_area_ratio:.4f},{self.bpu_face_max_area_ratio:.4f}] "
                f"target={self.bpu_face_target_area_ratio:.4f}"
            )
            self._log_bpu_methods_once()
        except Exception as exc:
            print(f"[BPU] 初始化失败: {exc}")

    def _log_bpu_methods_once(self):
        if self._bpu_method_list_logged or self.bpu_detector is None:
            return
        try:
            methods = []
            for name in dir(self.bpu_detector):
                if name.startswith("_"):
                    continue
                fn = getattr(self.bpu_detector, name, None)
                if callable(fn):
                    methods.append(name)
            # 只输出最相关方法，避免日志刷屏
            focus = [
                n for n in methods
                if any(k in n.lower() for k in ("pred", "infer", "detect", "process", "forward", "run", "post", "pre"))
            ]
            if not focus:
                focus = methods[:30]
            print(f"[BPU] 可调用方法: {', '.join(focus)}")
        except Exception as exc:
            print(f"[BPU] 方法枚举失败: {exc}")
        finally:
            self._bpu_method_list_logged = True

    def _open_orbbec(self) -> bool:
        if not ORBBEC_AVAILABLE:
            return False
        try:
            self.ob_pipeline = Pipeline()
            self.ob_config = OBConfig()
            profiles = self.ob_pipeline.get_stream_profile_list(OBSensorType.COLOR_SENSOR)
            profile = None
            # 先尝试用户配置，再回退常见 RGB 配置
            candidates = [
                (self.frame_width, self.frame_height, self.frame_fps),
                (640, 480, 30),
                (1280, 720, 30),
                (640, 480, 15),
            ]
            for width, height, fps in candidates:
                try:
                    profile = profiles.get_video_stream_profile(width, height, OBFormat.RGB, fps)
                    print(f"[Orbbec] 使用 RGB profile: {width}x{height}@{fps}")
                    break
                except Exception:
                    continue
            if profile is None:
                try:
                    profile = profiles.get_default_video_stream_profile()
                except Exception:
                    profile = None
            if profile is None:
                print("[Orbbec] 未找到可用 RGB profile")
                return False
            self.ob_config.enable_stream(profile)
            self.ob_pipeline.start(self.ob_config)
            self._use_orbbec = True
            print("[Orbbec] RGB 流启动成功")
            return True
        except Exception as exc:
            print(f"[Orbbec] 启动失败，回退 OpenCV: {exc}")
            self._use_orbbec = False
            return False

    def run(self):
        self.running = True
        self._init_detector()
        try:
            requested_orbbec = self.camera_backend in ("auto", "orbbec")
            if requested_orbbec:
                self._open_orbbec()

            if not self._use_orbbec:
                self.cap = cv2.VideoCapture(self.camera_index)
                if not self.cap.isOpened():
                    print(f"[错误] 无法打开相机 {self.camera_index}")
                    return
                # USB 摄像头容错：优先 MJPG，降低读取失败概率
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
                self.cap.set(cv2.CAP_PROP_FPS, self.frame_fps)

            while self.running:
                try:
                    if self._use_orbbec:
                        ret, frame = self._read_orbbec_frame()
                    else:
                        ret, frame = self.cap.read()
                    if not ret:
                        if self._use_orbbec:
                            self._orbbec_fail_count += 1
                            # 连续失败时自动重启 Orbbec pipeline
                            if self._orbbec_fail_count >= 30:
                                print("[Orbbec] 连续取帧失败，尝试重启相机流...")
                                try:
                                    self._close_capture()
                                except Exception:
                                    pass
                                self._use_orbbec = False
                                self._open_orbbec()
                                self._orbbec_fail_count = 0
                        now = time.time()
                        if (now - self._last_read_fail_log_ts) >= 1.0:
                            print("[相机] 帧读取失败")
                            self._last_read_fail_log_ts = now
                        time.sleep(0.05)
                        continue
                    self._orbbec_fail_count = 0
                    self._fps_capture_count += 1
                    # 确认帧有效
                    if frame is None or frame.size == 0:
                        now = time.time()
                        if (now - self._last_read_fail_log_ts) >= 1.0:
                            print("[相机] 帧为空!")
                            self._last_read_fail_log_ts = now
                        time.sleep(0.05)
                        continue

                    # 稳定版：采集后立即检测并更新控制
                    timing = TraceTiming(t_capture=time.time())
                    self._detect_face(frame, timing)
                    self._fps_detect_count += 1
                    self._update_gimbal(timing)
                    self._update_perf_window()

                    # 存最新帧（UI 线程绘制，包含检测框）
                    with self.frame_lock:
                        self.latest_frame = frame.copy()
                except Exception:
                    import traceback
                    traceback.print_exc()
                    time.sleep(0.05)
        finally:
            self._close_capture()

    def _update_perf_window(self):
        now = time.time()
        elapsed = now - self._fps_window_start
        if elapsed < 1.0:
            return
        self._capture_fps = self._fps_capture_count / elapsed
        self._detect_fps = self._fps_detect_count / elapsed
        self._fps_capture_count = 0
        self._fps_detect_count = 0
        self._fps_window_start = now

    def get_perf_status(self) -> dict:
        return {
            "capture_fps": round(self._capture_fps, 1),
            "detect_fps": round(self._detect_fps, 1),
            "detector_backend": self.detector_backend,
        }

    def _read_orbbec_frame(self):
        if not self.running:
            return False, None
        try:
            frames = self.ob_pipeline.wait_for_frames(30)
            if frames is None:
                return False, None
            color_frame = frames.get_color_frame()
            if color_frame is None:
                return False, None
            width = color_frame.get_width()
            height = color_frame.get_height()
            data = np.frombuffer(color_frame.get_data(), dtype=np.uint8)
            if data.size < width * height * 3:
                return False, None
            rgb = data[: width * height * 3].reshape((height, width, 3))
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            return True, bgr
        except Exception as exc:
            now = time.time()
            msg = str(exc)
            if (now - self._last_orbbec_err_log_ts) >= 1.0:
                if msg:
                    print(f"[Orbbec] 取帧异常: {msg}")
                else:
                    print("[Orbbec] 取帧异常")
                self._last_orbbec_err_log_ts = now
            self._last_orbbec_err = msg
            return False, None

    def _boxes_from_array(self, arr: np.ndarray):
        if arr is None or not hasattr(arr, "shape") or arr.size == 0:
            return []
        if len(arr.shape) != 2 or arr.shape[1] < 4:
            return []
        work = arr
        # 常见检测输出: [x1,y1,x2,y2,score,cls,...]
        if self.bpu_prefer_person_class and arr.shape[1] >= 6:
            try:
                cls_col = arr[:, 5].astype(float)
                person_mask = np.abs(cls_col - 0.0) < 0.5
                if np.any(person_mask):
                    work = arr[person_mask]
            except Exception:
                work = arr

        # 如果带 score 列，应用与 YOLO 一致的阈值，减少低置信误检
        if work.shape[1] >= 5:
            try:
                conf_col = work[:, 4].astype(float)
                conf_mask = conf_col >= float(self.yolo_conf)
                if np.any(conf_mask):
                    work = work[conf_mask]
            except Exception:
                pass

        boxes = work[:, :4].astype(float)
        out = []
        for x1, y1, x2, y2 in boxes:
            out.append((int(x1), int(y1), int(x2), int(y2)))
        return out

    def _extract_boxes_from_output(self, out):
        """递归解析后处理输出，尽量提取所有候选框"""
        if out is None:
            return []
        model_zoo_boxes = self._extract_boxes_from_model_zoo_output(out)
        if model_zoo_boxes:
            return model_zoo_boxes
        if isinstance(out, np.ndarray):
            return self._boxes_from_array(out)
        if isinstance(out, (list, tuple)):
            boxes = []
            for item in out:
                boxes.extend(self._extract_boxes_from_output(item))
            return boxes
        if isinstance(out, dict):
            boxes = []
            # 常见字段优先
            for key in ("boxes", "bboxes", "bbox", "det", "dets", "pred", "results"):
                if key in out:
                    boxes.extend(self._extract_boxes_from_output(out.get(key)))
            if boxes:
                return boxes
            # 兜底遍历所有 value
            for v in out.values():
                boxes.extend(self._extract_boxes_from_output(v))
            return boxes
        if hasattr(out, "boxes"):
            return self._extract_boxes_from_output(getattr(out, "boxes"))
        return []

    def _extract_boxes_from_model_zoo_output(self, out):
        """解析 Model Zoo detect 输出: [(class_id, score, x1, y1, x2, y2), ...]。"""
        if not isinstance(out, (list, tuple)):
            return []
        boxes = []
        for item in out:
            if not isinstance(item, (list, tuple)) or len(item) < 6:
                continue
            try:
                score = float(item[1])
                if score < float(self.yolo_conf):
                    continue
                x1, y1, x2, y2 = item[2:6]
                boxes.append((int(x1), int(y1), int(x2), int(y2)))
            except Exception:
                continue
        return boxes

    def _extract_yolov8_face_boxes_from_output(self, out, frame):
        """解析 yolov8-face 导出的 raw 输出: [1, 5, N] / [5, N] / [N, 5]."""
        if out is None:
            return []
        logits_pred = self._build_yolov8_face_pred_from_logits_outputs(out)
        if logits_pred is not None:
            return self._boxes_from_yolov8_face_raw(logits_pred, frame)
        if isinstance(out, np.ndarray):
            return self._boxes_from_yolov8_face_raw(out, frame)
        if hasattr(out, "numpy") and callable(getattr(out, "numpy")):
            try:
                return self._boxes_from_yolov8_face_raw(out.numpy(), frame)
            except Exception:
                pass
        if hasattr(out, "data"):
            try:
                return self._boxes_from_yolov8_face_raw(np.asarray(out.data), frame)
            except Exception:
                pass
        if isinstance(out, (list, tuple)):
            boxes = []
            for item in out:
                boxes.extend(self._extract_yolov8_face_boxes_from_output(item, frame))
            return boxes
        if isinstance(out, dict):
            boxes = []
            for v in out.values():
                boxes.extend(self._extract_yolov8_face_boxes_from_output(v, frame))
            return boxes
        return []

    def _build_yolov8_face_pred_from_logits_outputs(self, out):
        arrays = []

        def collect(v):
            if v is None:
                return
            if isinstance(v, np.ndarray):
                arrays.append(np.asarray(v))
            elif hasattr(v, "numpy") and callable(getattr(v, "numpy")):
                try:
                    arrays.append(np.asarray(v.numpy()))
                except Exception:
                    pass
            elif hasattr(v, "data"):
                try:
                    arrays.append(np.asarray(v.data))
                except Exception:
                    pass
            elif isinstance(v, dict):
                for item in v.values():
                    collect(item)
            elif isinstance(v, (list, tuple)):
                for item in v:
                    collect(item)

        collect(out)
        if len(arrays) < 2:
            return None

        coords = None
        logits = None
        for arr in arrays:
            work = arr[0] if arr.ndim == 3 and arr.shape[0] == 1 else arr
            if work.ndim != 2:
                continue
            if work.shape[0] == 4 or work.shape[1] == 4:
                candidate = work if work.shape[0] == 4 else work.T
                if candidate.ndim == 2 and candidate.shape[0] == 4:
                    coords = candidate.astype(float)
                continue
            if work.shape[0] == 1 or work.shape[1] == 1:
                candidate = work.reshape(-1)
                logits = candidate.astype(float)

        if coords is None or logits is None:
            return None
        if coords.shape[1] != logits.shape[0]:
            return None
        if not self._bpu_raw_stats_logged:
            try:
                print(
                    "[BPU] yolov8-face logits统计: "
                    f"logits=[{float(np.nanmin(logits)):.3f},{float(np.nanmax(logits)):.3f}]"
                )
            except Exception:
                pass
        try:
            gain = float(os.environ.get("HEAD_BPU_SCORE_GAIN", "1.0"))
        except ValueError:
            gain = 1.0
        try:
            bias = float(os.environ.get("HEAD_BPU_SCORE_BIAS", "0.0"))
        except ValueError:
            bias = 0.0
        logits = logits * gain + bias
        scores = 1.0 / (1.0 + np.exp(-logits))
        return np.concatenate([coords, scores.reshape(1, -1)], axis=0)

    def _describe_bpu_output(self, out, depth: int = 0):
        if depth > 2:
            return "..."
        if isinstance(out, np.ndarray):
            return f"ndarray shape={list(out.shape)} dtype={out.dtype}"
        if isinstance(out, (list, tuple)):
            items = [self._describe_bpu_output(v, depth + 1) for v in list(out)[:4]]
            extra = "" if len(out) <= 4 else f", ... len={len(out)}"
            return f"{type(out).__name__}({'; '.join(items)}{extra})"
        if isinstance(out, dict):
            items = []
            for idx, (k, v) in enumerate(out.items()):
                if idx >= 4:
                    items.append(f"... len={len(out)}")
                    break
                items.append(f"{k}: {self._describe_bpu_output(v, depth + 1)}")
            return "dict(" + "; ".join(items) + ")"
        shape = getattr(out, "shape", None)
        dtype = getattr(out, "dtype", None)
        if shape is not None:
            return f"{type(out).__name__} shape={shape} dtype={dtype}"
        return type(out).__name__

    def _build_bgr_bpu_input(self, frame):
        model_name = getattr(self.bpu_detector, "model_name", None)
        input_names = getattr(self.bpu_detector, "input_names", None)
        input_w = int(getattr(self.bpu_detector, "input_W", self.yolo_imgsz or 320))
        input_h = int(getattr(self.bpu_detector, "input_H", self.yolo_imgsz or 320))
        if not model_name or not input_names or len(input_names) != 1:
            return None

        resized = cv2.resize(frame, (input_w, input_h), interpolation=cv2.INTER_LINEAR)
        layout = os.environ.get("HEAD_BPU_BGR_LAYOUT", "NCHW").strip().upper()
        dtype_name = os.environ.get("HEAD_BPU_BGR_DTYPE", "int8").strip().lower()
        dtype = np.uint8 if dtype_name in ("uint8", "u8") else np.int8
        if dtype == np.int8:
            int8_mode = os.environ.get("HEAD_BPU_BGR_INT8_MODE", "centered").strip().lower()
            if int8_mode in ("raw", "wrap"):
                data = resized.astype(np.int8)
            else:
                data = np.clip(resized.astype(np.int16) - 128, -128, 127).astype(np.int8)
        else:
            data = resized.astype(np.uint8)
        if layout == "NHWC":
            tensor = np.expand_dims(data, axis=0)
        else:
            tensor = np.expand_dims(data.transpose(2, 0, 1), axis=0)
        return {model_name: {input_names[0]: tensor}}

    def _boxes_from_yolov8_face_raw(self, arr: np.ndarray, frame):
        if arr is None or not hasattr(arr, "shape") or arr.size == 0:
            return []
        work = np.asarray(arr)
        if work.ndim == 3 and work.shape[0] == 1:
            work = work[0]
        if work.ndim != 2:
            return []
        if work.shape[0] == 5:
            pred = work.T
        elif work.shape[1] == 5:
            pred = work
        else:
            return []

        img_h, img_w = frame.shape[:2]
        in_size = float(max(1, int(self.yolo_imgsz or 320)))
        conf_thres = float(self.yolo_conf)

        boxes_xywh = pred[:, :4].astype(float)
        scores = pred[:, 4].astype(float)
        if scores.size and (float(np.nanmin(scores)) < 0.0 or float(np.nanmax(scores)) > 1.0):
            scores = 1.0 / (1.0 + np.exp(-scores))
        if not self._bpu_raw_stats_logged:
            try:
                coord_min = float(np.nanmin(boxes_xywh))
                coord_max = float(np.nanmax(boxes_xywh))
                score_min = float(np.nanmin(scores))
                score_max = float(np.nanmax(scores))
                over = int(np.sum(scores >= conf_thres))
                print(
                    "[BPU] yolov8-face raw统计: "
                    f"coord=[{coord_min:.3f},{coord_max:.3f}] "
                    f"score=[{score_min:.4f},{score_max:.4f}] "
                    f"conf={conf_thres:.2f} keep={over}/{scores.size}"
                )
            except Exception:
                pass
            self._bpu_raw_stats_logged = True
        mask = scores >= conf_thres
        if not np.any(mask):
            return []
        boxes_xywh = boxes_xywh[mask]
        scores = scores[mask]

        nms_boxes = []
        nms_scores = []
        scaled_boxes = []
        coord_max = float(np.nanmax(boxes_xywh)) if boxes_xywh.size else 0.0
        normalized_coords = coord_max <= 2.0
        sx = float(img_w) if normalized_coords else float(img_w) / in_size
        sy = float(img_h) if normalized_coords else float(img_h) / in_size
        for (cx, cy, bw, bh), score in zip(boxes_xywh, scores):
            if bw <= 1 or bh <= 1:
                if not normalized_coords:
                    continue
            x1 = (cx - bw * 0.5) * sx
            y1 = (cy - bh * 0.5) * sy
            x2 = (cx + bw * 0.5) * sx
            y2 = (cy + bh * 0.5) * sy
            nb = self._normalize_box((x1, y1, x2, y2), img_w, img_h)
            if nb is None:
                continue
            x1i, y1i, x2i, y2i = nb
            nms_boxes.append([x1i, y1i, x2i - x1i, y2i - y1i])
            nms_scores.append(float(score))
            scaled_boxes.append(nb)

        if not scaled_boxes:
            return []
        try:
            keep = cv2.dnn.NMSBoxes(nms_boxes, nms_scores, conf_thres, 0.45)
            if len(keep) == 0:
                return []
            keep = np.asarray(keep).reshape(-1).tolist()
            return [scaled_boxes[i] for i in keep if 0 <= i < len(scaled_boxes)]
        except Exception:
            return scaled_boxes

    def _normalize_box(self, box, img_w: int, img_h: int):
        x1, y1, x2, y2 = map(int, box)
        x1 = max(0, min(img_w - 1, x1))
        y1 = max(0, min(img_h - 1, y1))
        x2 = max(0, min(img_w - 1, x2))
        y2 = max(0, min(img_h - 1, y2))
        if x2 <= x1 or y2 <= y1:
            return None
        return (x1, y1, x2, y2)

    @staticmethod
    def _pick_largest_box(boxes):
        if not boxes:
            return None
        return max(boxes, key=lambda b: max(0, b[2] - b[0]) * max(0, b[3] - b[1]))

    def _pick_face_like_bpu_box(self, frame, boxes):
        if not boxes:
            return None
        img_h, img_w = frame.shape[:2]
        norm_boxes = []
        for b in boxes:
            nb = self._normalize_box(b, img_w, img_h)
            if nb is not None:
                norm_boxes.append(nb)
        if not norm_boxes:
            return None

        if not self.bpu_face_filter_enable:
            return self._pick_largest_box(norm_boxes)

        # 人脸候选评分：纵横比+面积比例+中心优先
        scored = []
        target_area = max(1e-6, float(self.bpu_face_target_area_ratio))
        frame_area = float(img_w * img_h)
        for x1, y1, x2, y2 in norm_boxes:
            bw = float(x2 - x1)
            bh = float(y2 - y1)
            if bw <= 1 or bh <= 1:
                continue
            ar = bw / bh
            area_ratio = (bw * bh) / frame_area
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5
            cx_n = (cx - img_w * 0.5) / (img_w * 0.5)
            cy_n = (cy - img_h * 0.5) / (img_h * 0.5)
            center_dist = math.sqrt(cx_n * cx_n + cy_n * cy_n)

            if ar < self.bpu_face_min_ar or ar > self.bpu_face_max_ar:
                continue
            if area_ratio < self.bpu_face_min_area_ratio or area_ratio > self.bpu_face_max_area_ratio:
                continue
            if (cy / max(1.0, img_h)) > 0.88:
                continue

            center_score = 1.0 - min(1.0, center_dist / 1.15)
            size_score = 1.0 - min(1.0, abs(area_ratio - target_area) / target_area)
            score = center_score * 0.65 + size_score * 0.35
            scored.append((score, (x1, y1, x2, y2)))

        if scored:
            scored.sort(key=lambda x: x[0], reverse=True)
            return scored[0][1]
        # 筛选不到“像脸”的候选时，回退到原始最大框，确保检测不断流。
        return self._pick_largest_box(norm_boxes)

    def _try_bpu_pipeline(self, frame):
        """优先走官方三段式：pre_process -> forward -> post_process"""
        pre_fn = getattr(self.bpu_detector, "pre_process", None)
        fwd_fn = getattr(self.bpu_detector, "forward", None)
        post_fn = getattr(self.bpu_detector, "post_process", None)
        if not callable(pre_fn) or not callable(fwd_fn):
            return None

        try:
            prep = pre_fn(frame)
        except Exception as exc:
            prep = self._build_bgr_bpu_input(frame)
            if prep is not None:
                if not self._bpu_stage_error_logged:
                    print("[BPU] 官方pre_process不适配，改用BGR单输入兜底")
                    self._bpu_stage_error_logged = True
            else:
                if not self._bpu_stage_error_logged:
                    print(f"[BPU] pre_process失败: {type(exc).__name__}: {exc}")
                    self._bpu_stage_error_logged = True
                raise

        # forward 调用候选（兼容不同版本签名）
        forward_out = None
        forward_errors = []
        forward_calls = []
        if isinstance(prep, dict):
            # 常见情况：dict(input_name -> tensor)
            forward_calls.append(lambda: fwd_fn(prep))
            forward_calls.append(lambda: fwd_fn(**prep))
            forward_calls.append(lambda: fwd_fn(*prep.values()))
        elif isinstance(prep, (list, tuple)):
            forward_calls.append(lambda: fwd_fn(*prep))
            forward_calls.append(lambda: fwd_fn(prep))
        else:
            forward_calls.append(lambda: fwd_fn(prep))

        for call in forward_calls:
            try:
                forward_out = call()
                break
            except Exception as exc:
                forward_errors.append(exc)
                continue

        if forward_out is None:
            if forward_errors:
                if not self._bpu_stage_error_logged:
                    print(f"[BPU] forward失败: {type(forward_errors[-1]).__name__}: {forward_errors[-1]}")
                    self._bpu_stage_error_logged = True
                raise forward_errors[-1]
            return None

        if not self._bpu_forward_shape_logged:
            print(f"[BPU] forward输出: {self._describe_bpu_output(forward_out)}")
            self._bpu_forward_shape_logged = True

        boxes = self._extract_yolov8_face_boxes_from_output(forward_out, frame)
        if boxes:
            return boxes

        if callable(post_fn):
            post_errors = []
            img_w = int(frame.shape[1])
            img_h = int(frame.shape[0])
            # 优先按签名精确传参，避免 "unexpected keyword" / "missing img_h"。
            post_calls = []
            try:
                sig = inspect.signature(post_fn)
                params = sig.parameters

                def _build_kwargs():
                    kwargs = {}
                    for name in params.keys():
                        key = name.lower()
                        if key in ("img_w", "width", "w"):
                            kwargs[name] = img_w
                        elif key in ("img_h", "height", "h"):
                            kwargs[name] = img_h
                        elif key in ("score_thres", "score_thresh", "conf_thres", "conf_thresh", "confidence"):
                            kwargs[name] = float(self.yolo_conf)
                        elif key in ("nms_thres", "nms_thresh", "iou_thres", "iou_thresh"):
                            kwargs[name] = 0.45
                    return kwargs

                kw = _build_kwargs()
                post_calls.append(lambda: post_fn(forward_out, **kw))
            except Exception:
                pass

            # 兜底：常见位置参数组合
            post_calls.extend(
                [
                    lambda: post_fn(forward_out),
                    lambda: post_fn(forward_out, img_w, img_h),
                    lambda: post_fn(forward_out, img_h, img_w),
                    lambda: post_fn(forward_out, frame),
                    lambda: post_fn(forward_out, frame.shape[:2]),
                ]
            )
            for call in post_calls:
                try:
                    post_out = call()
                    boxes = self._extract_boxes_from_output(post_out)
                    if boxes:
                        return boxes
                except Exception as exc:
                    post_errors.append(exc)
                    continue
            # post_process 存在但没解析到框，最后尝试直接解析 forward 输出
            boxes = self._extract_boxes_from_output(forward_out)
            if boxes:
                return boxes
            boxes = self._extract_yolov8_face_boxes_from_output(forward_out, frame)
            if boxes:
                return boxes
            if post_errors:
                if not self._bpu_stage_error_logged:
                    print(f"[BPU] post_process失败: {type(post_errors[-1]).__name__}: {post_errors[-1]}")
                    self._bpu_stage_error_logged = True
                raise post_errors[-1]
            return None

        boxes = self._extract_boxes_from_output(forward_out)
        if boxes:
            return boxes
        return self._extract_yolov8_face_boxes_from_output(forward_out, frame)

    def _detect_face_with_bpu(self, frame):
        if not self._bpu_ready or self.bpu_detector is None:
            return None

        # Model Zoo 官方端到端流程：预处理 -> BPU forward -> YOLO 后处理。
        last_exc = None
        end2end_fn = getattr(self.bpu_detector, "end2end_forward", None)
        if callable(end2end_fn):
            try:
                out = end2end_fn(frame)
                boxes = self._extract_boxes_from_output(out)
                if boxes:
                    picked = self._pick_face_like_bpu_box(frame, boxes)
                    if picked is not None:
                        return picked
            except Exception as exc:
                last_exc = exc
                if not self._bpu_logged_unavailable:
                    print(f"[BPU] Model Zoo end2end_forward失败: {exc}")
                    self._bpu_logged_unavailable = True

        # Model Zoo 检测器只支持 end2end_forward(frame) 处理实时帧。
        # 它的 __call__ 接收图片路径，不能用 ndarray 相机帧继续兜底。
        if self.bpu_detector_flavor == "model_zoo":
            return None

        # 再按旧 demo 三段式走，避免触发单输入 run() 错误
        try:
            boxes = self._try_bpu_pipeline(frame)
            if boxes:
                picked = self._pick_face_like_bpu_box(frame, boxes)
                if picked is not None:
                    return picked
        except Exception as exc:
            last_exc = exc

        # 再兼容不同 demo 版本中 detector 的其他推理接口命名（不直接调用 run）
        callables = (
            "predict",
            "detect",
            "inference",
            "infer",
            "process",
            "process_frame",
            "__call__",
        )
        for name in callables:
            fn = getattr(self.bpu_detector, name, None)
            if fn is None:
                continue
            try:
                sig = inspect.signature(fn)
                # bound method：常见为 (frame) 或无参
                argc = len(sig.parameters)
                if argc == 0:
                    out = fn()
                else:
                    out = fn(frame)
                # 常见返回：ndarray / list[ndarray] / tuple(...)
                boxes = self._extract_boxes_from_output(out)
                if not boxes:
                    boxes = self._extract_yolov8_face_boxes_from_output(out, frame)
                if boxes:
                    picked = self._pick_face_like_bpu_box(frame, boxes)
                    if picked is not None:
                        return picked
            except Exception as exc:
                last_exc = exc
                continue

        if not self._bpu_logged_unavailable:
            if last_exc is not None:
                print(f"[BPU] 推理接口调用失败，回退 YOLO: {last_exc}")
            else:
                print("[BPU] 未匹配到可用推理接口，回退 YOLO")
            self._bpu_logged_unavailable = True
        # 仅回退本帧，不永久关闭 BPU，避免偶发异常后无法恢复
        return None

    def _detect_face(self, frame, timing):
        """检测人脸并计算偏移（仅 YOLOv8）"""
        # [埋点] t_detect_done 初始值（YOLO 推理完成后会被覆盖）
        timing.t_detect_done = time.time()
        h, w = frame.shape[:2]
        center_x, center_y = w // 2, h // 2

        # 相机 FOV（可通过参数或环境变量校准）
        FOV_X = self.fov_x
        FOV_Y = self.fov_y

        face_found = False
        yaw = 0.0
        pitch = 0.0

        x1 = y1 = x2 = y2 = None
        # BPU 检测优先（仅当选择了 bpu 且可用）
        if self.detector_backend == "bpu" and self._bpu_ready:
            bpu_box = self._detect_face_with_bpu(frame)
            timing.t_detect_done = time.time()
            if bpu_box is not None:
                x1, y1, x2, y2 = bpu_box

        # 回退 YOLO 检测
        if x1 is None and self.yolo_model:
            results = self.yolo_model(
                frame,
                verbose=False,
                conf=self.yolo_conf,
                imgsz=self.yolo_imgsz,
            )[0]
            # [埋点] t_detect_done：YOLO 推理完成时刻（在任何后处理之前）
            timing.t_detect_done = time.time()
            if results.boxes is not None and len(results.boxes) > 0:
                boxes = results.boxes.xyxy.cpu().numpy()
                areas = [(bx2 - bx1) * (by2 - by1) for bx1, by1, bx2, by2 in boxes]
                largest_idx = areas.index(max(areas))
                x1, y1, x2, y2 = map(int, boxes[largest_idx])

        if x1 is not None:
            raw_cx = (x1 + x2) // 2
            raw_cy = (y1 + y2) // 2
            # 对坐标做一阶平滑滤波
            if self._smooth_cx is None:
                self._smooth_cx = float(raw_cx)
                self._smooth_cy = float(raw_cy)
            else:
                self._smooth_cx = self._smooth_cx * (1 - self._face_smooth_factor) + float(raw_cx) * self._face_smooth_factor
                self._smooth_cy = self._smooth_cy * (1 - self._face_smooth_factor) + float(raw_cy) * self._face_smooth_factor
            face_center_x = int(self._smooth_cx)
            face_center_y = int(self._smooth_cy)
            face_found = True
            norm_x = (face_center_x - center_x) / (w / 2)
            norm_y = (face_center_y - center_y) / (h / 2)
            yaw = norm_x * (FOV_X / 2)
            pitch = -norm_y * (FOV_Y / 2)
            # 画人脸框（供视频预览）
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.circle(frame, (face_center_x, face_center_y), 5, (0, 255, 255), -1)

        # 画画面中心（供视频预览）
        cv2.circle(frame, (center_x, center_y), 5, (255, 0, 0), -1)

        # 无人脸时清除平滑坐标（下次检测到时重新初始化）
        if not face_found:
            self._smooth_cx = None
            self._smooth_cy = None

        # 无人脸时保持最后有效方向，不回中
        if face_found:
            self._last_valid_yaw = yaw
            self._last_valid_pitch = pitch
            # 实时更新边缘方向：只要人在边缘就立即更新方向（覆盖旧方向）
            EDGE_THRESHOLD = 0.75  # 降低阈值，让边缘检测更灵敏
            if abs(norm_x) > EDGE_THRESHOLD:
                self._last_edge_direction = 'left' if norm_x < 0 else 'right'
            elif abs(norm_y) > EDGE_THRESHOLD:
                self._last_edge_direction = 'up' if norm_y < 0 else 'down'
            # else: 不在边缘时不清除 last_edge，保留上一次的方向（追边继续需要）
        else:
            yaw = self._last_valid_yaw
            pitch = self._last_valid_pitch

        self.face_found = face_found
        self.face_yaw = yaw
        self.face_pitch = pitch

    def _update_gimbal(self, timing):
        """将人脸偏移写入控制器（含埋点）"""
        if self.controller:
            try:
                # [埋点] t_queue_put：写入队列时刻
                timing.t_queue_put = time.time()
                self.controller.set_face_offset(self.face_yaw, self.face_pitch, self.face_found, self._last_edge_direction, timing)
            except Exception:
                pass  # 静默忽略，防止相机线程崩溃

    def get_latest_frame(self):
        with self.frame_lock:
            return self.latest_frame

    def stop(self):
        self.running = False
        # 尝试主动停止 pipeline，避免 wait_for_frames 长时间阻塞导致 join 超时
        try:
            if self.ob_pipeline:
                self.ob_pipeline.stop()
        except Exception:
            pass
        # 不在此直接 stop pipeline，避免与读取线程竞争导致 Resource busy
        # 由 run() 的 finally 统一收尾

    def _close_capture(self):
        if self.ob_pipeline:
            try:
                self.ob_pipeline.stop()
            except Exception:
                pass
            self.ob_pipeline = None
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None


# ============================================================================
# 语音桥接（阶段3）
# ============================================================================

class VoiceCommandBridge:
    ACTIONS = (
        "home",
        "look_left",
        "look_right",
        "nod",
        "shake",
        "start_tracking",
        "stop_tracking",
        "idle_on",
        "idle_off",
        "look_up",
        "look_down",
    )

    def __init__(self, app: "FaceTrackingGUI"):
        self.app = app
        self.proc: Optional[subprocess.Popen] = None
        self.thread: Optional[threading.Thread] = None
        self.stop_event = threading.Event()
        self.command_cfg = {}
        self.last_cmd: Optional[str] = None
        self.last_cmd_time = 0.0
        self.cooldown = 1.0
        self.last_line_time = 0.0
        self.dify_enabled = DIFY_ENABLE
        self.dify_api_base = DIFY_API_BASE
        self.dify_api_key = DIFY_API_KEY
        self.dify_user_id = DIFY_USER_ID
        self.dify_timeout_sec = DIFY_TIMEOUT_SEC
        self.dify_chat_timeout_sec = max(1.0, DIFY_CHAT_TIMEOUT_SEC)
        self.dify_correct_timeout_sec = max(0.3, DIFY_CORRECT_TIMEOUT_SEC)
        self.dify_correct_enable = DIFY_CORRECT_ENABLE
        self.dify_min_text_len = max(1, DIFY_MIN_TEXT_LEN)
        self.dify_cooldown_sec = max(0.0, DIFY_COOLDOWN_SEC)
        self.dify_min_zh_ratio = max(0.0, min(1.0, DIFY_MIN_ZH_RATIO))
        self.dify_skip_log_interval_sec = max(0.2, DIFY_SKIP_LOG_INTERVAL_SEC)
        self._dify_last_call_ts = 0.0
        self._dify_conversation_id = ""
        self._dify_last_skip_log_ts = 0.0
        self.tts_enabled = TTS_ENABLE
        self.tts_max_chars = max(20, TTS_MAX_CHARS)
        self.tts_cooldown_sec = max(0.0, TTS_COOLDOWN_SEC)
        self.tts_timeout_sec = max(5.0, TTS_TIMEOUT_SEC)
        self.tts_backend_pref = TTS_BACKEND if TTS_BACKEND in ("auto", "edge", "espeak", "spd-say", "powershell") else "auto"
        self.tts_espeak_speed = max(120, min(320, TTS_ESPEAK_SPEED))
        self.tts_espeak_voice = TTS_ESPEAK_VOICE.strip() or "zh"
        self.tts_edge_voice = TTS_EDGE_VOICE
        self._tts_last_ts = 0.0
        self._tts_queue: queue.Queue = queue.Queue(maxsize=1)
        self._tts_thread: Optional[threading.Thread] = None
        self._tts_backend = self._pick_tts_backend()
        self._tts_warned_unavailable = False

    def _log(self, msg: str) -> None:
        self.app._log(f"[语音] {msg}")

    def _check_paths(self) -> list[str]:
        required = {
            "SHERPA_BIN": SHERPA_BIN,
            "VAD_MODEL_PATH": VAD_MODEL_PATH,
            "MODEL_PATH": MODEL_PATH,
            "TOKENS_PATH": TOKENS_PATH,
        }
        return [f"{k}: {v}" for k, v in required.items() if not os.path.exists(v)]

    def _load_command_cfg(self) -> dict:
        cfg = {"replacements": {}, "direct_any": {}}
        if VOICE_COMMAND_CONFIG_PATH.exists():
            try:
                user_cfg = json.loads(VOICE_COMMAND_CONFIG_PATH.read_text(encoding="utf-8"))
                if isinstance(user_cfg, dict):
                    cfg.update({k: v for k, v in user_cfg.items() if isinstance(v, (dict, list))})
            except Exception as exc:
                self._log(f"命令配置读取失败，使用最小规则: {exc}")
        else:
            self._log(f"未找到命令配置: {VOICE_COMMAND_CONFIG_PATH}")
        return cfg

    @staticmethod
    def _normalize_text(text: str) -> str:
        t = text.strip()
        t = re.sub(r"\s+", "", t)
        t = re.sub(r"<[^>]*>", "", t)
        return t

    def _apply_replacements(self, text: str) -> str:
        rep = self.command_cfg.get("replacements", {})
        if not isinstance(rep, dict):
            return text
        t = text
        for src, dst in rep.items():
            t = t.replace(str(src), str(dst))
        return t

    @staticmethod
    def _extract_recognition_text(line: str) -> Optional[str]:
        line = line.strip()
        if not line:
            return None

        # 1) sherpa 常见格式: "0: 你好" / "0:你好" / "0：你好"
        m = re.match(r"^\d+\s*[:：]\s*(.+)$", line)
        if m:
            text = m.group(1).strip()
            return text or None

        # 2) 一些实现会带前缀: "识别结果: 你好" / "ASR: 你好" / "text: hello"
        m = re.match(r"^(?:识别文本|识别结果|ASR|asr|result|text)\s*[:：]\s*(.+)$", line)
        if m:
            text = m.group(1).strip()
            return text or None

        # 3) 兜底：整行本身就是中文文本（避免把英文日志误当识别结果）
        if re.search(r"[\u4e00-\u9fff]", line):
            if not re.search(r"(model|thread|error|warning|INFO|DEBUG|token|vad|sample|frame)", line, re.I):
                return line
        return None

    def _parse_action(self, text: str) -> Optional[str]:
        t = self._apply_replacements(self._normalize_text(text))
        if not t:
            return None

        def _contains_any(keywords) -> bool:
            return isinstance(keywords, list) and any(str(k) in t for k in keywords)

        def _match_exact_action(exact_map: dict, action: str) -> bool:
            kws = exact_map.get(action, [])
            if not isinstance(kws, list):
                return False
            # 优先长词，避免“待机”抢掉“停止待机”
            for kw in sorted((str(k) for k in kws), key=len, reverse=True):
                if kw and kw in t:
                    return True
            return False

        direct_any = self.command_cfg.get("direct_any", {})
        if not isinstance(direct_any, dict):
            direct_any = {}

        # 1) 先走 exact（短语级命令），并优先“停止类”避免误触发“开始类”
        exact = self.command_cfg.get("exact", {})
        if isinstance(exact, dict):
            priority = [
                "stop_tracking",
                "idle_off",
                "start_tracking",
                "idle_on",
                "look_up",
                "look_down",
                "home",
                "look_left",
                "look_right",
                "nod",
                "shake",
            ]
            for cmd_name in priority:
                if cmd_name in self.ACTIONS and _match_exact_action(exact, cmd_name):
                    return cmd_name

        # 2) 再走 groups 组合规则（容错），同样优先 stop
        groups = self.command_cfg.get("groups", {})
        if isinstance(groups, dict):
            start_like = groups.get("start_like", [])
            stop_like = groups.get("stop_like", [])
            tracking_like = groups.get("tracking_like", [])
            idle_like = groups.get("idle_like", [])
            if _contains_any(stop_like) and _contains_any(idle_like):
                return "idle_off"
            if _contains_any(stop_like) and _contains_any(tracking_like):
                return "stop_tracking"
            if _contains_any(start_like) and _contains_any(tracking_like):
                return "start_tracking"
            if _contains_any(start_like) and _contains_any(idle_like):
                return "idle_on"

        # 3) 再走 direct_any（动作类关键词）
        for cmd_name in self.ACTIONS:
            if _contains_any(direct_any.get(cmd_name, [])):
                return cmd_name

        # 4) 兜底：常见抬头/低头表达（即使 json 未配置也可触发）
        if any(k in t for k in ("向上看", "往上看", "看上面", "抬头")):
            return "look_up"
        if any(k in t for k in ("向下看", "往下看", "看下面", "低头")):
            return "look_down"

        return None

    def _should_fire(self, cmd: str) -> bool:
        now = time.time()
        if cmd == self.last_cmd and (now - self.last_cmd_time) < self.cooldown:
            return False
        self.last_cmd = cmd
        self.last_cmd_time = now
        return True

    def _build_asr_command(self) -> list[str]:
        cmd = [
            SHERPA_BIN,
            f"--silero-vad-model={VAD_MODEL_PATH}",
            f"--omnilingual-asr-model={MODEL_PATH}",
            f"--tokens={TOKENS_PATH}",
            f"--num-threads={VOICE_NUM_THREADS}",
            f"--silero-vad-threshold={VOICE_VAD_THRESHOLD}",
            f"--silero-vad-min-speech-duration={VOICE_MIN_SPEECH_DURATION}",
            f"--silero-vad-min-silence-duration={VOICE_MIN_SILENCE_DURATION}",
        ]
        if VOICE_EXTRA_ARGS:
            try:
                cmd.extend(shlex.split(VOICE_EXTRA_ARGS))
            except Exception:
                self._log(f"VOICE_EXTRA_ARGS 解析失败，已忽略: {VOICE_EXTRA_ARGS}")
        return cmd

    def _cleanup_stale(self) -> None:
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=0.8)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        self.proc = None
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=0.8)
        self.thread = None
        if self._tts_thread and self._tts_thread.is_alive():
            self._tts_thread.join(timeout=0.8)
        self._tts_thread = None

    def _pick_tts_backend(self) -> str:
        def _available(name: str) -> bool:
            if name == "edge":
                return bool(shutil.which("edge-tts") and shutil.which("mpg123"))
            if name == "espeak":
                return bool(shutil.which("espeak"))
            if name == "spd-say":
                return bool(shutil.which("spd-say"))
            if name == "powershell":
                return os.name == "nt"
            return False

        # 显式指定后端时，优先使用指定项（不可用则回退 auto）
        if self.tts_backend_pref != "auto":
            if _available(self.tts_backend_pref):
                return self.tts_backend_pref
            self._log(f"[TTS] 指定后端不可用，自动回退: {self.tts_backend_pref}")

        # auto 策略：Windows 优先 powershell；Linux 优先 edge-tts（音质更好）
        if os.name == "nt" and _available("powershell"):
            return "powershell"
        for name in ("edge", "espeak", "spd-say"):
            if _available(name):
                return name
        return ""

    def _start_tts_worker(self) -> None:
        if not self.tts_enabled:
            return
        if not self._tts_backend:
            if not self._tts_warned_unavailable:
                self._log("[TTS] 未找到可用引擎（可安装 espeak 或 spd-say）")
                self._tts_warned_unavailable = True
            return
        if self._tts_thread and self._tts_thread.is_alive():
            return
        self._tts_thread = threading.Thread(target=self._tts_loop, daemon=True)
        self._tts_thread.start()
        self._log(f"[TTS] 已启用: {self._tts_backend}")

    def _tts_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                text = self._tts_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if not text:
                continue
            try:
                self._speak_now(text)
            except Exception as exc:
                self._log(f"[TTS] 播放失败: {exc}")

    def _speak_now(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        if self._tts_backend == "edge":
            with tempfile.NamedTemporaryFile(prefix="edge_tts_", suffix=".mp3", delete=False) as tmpf:
                mp3_path = tmpf.name
            try:
                subprocess.run(
                    ["edge-tts", "--voice", self.tts_edge_voice, "--text", text, "--write-media", mp3_path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=self.tts_timeout_sec,
                )
                subprocess.run(
                    ["mpg123", "-q", mp3_path],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=self.tts_timeout_sec,
                )
            finally:
                try:
                    os.remove(mp3_path)
                except Exception:
                    pass
            return
        if self._tts_backend == "espeak":
            subprocess.run(
                ["espeak", "-v", self.tts_espeak_voice, "-s", str(self.tts_espeak_speed), text],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=self.tts_timeout_sec,
            )
            return
        if self._tts_backend == "spd-say":
            subprocess.run(
                ["spd-say", "--wait", text],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=self.tts_timeout_sec,
            )
            return
        if self._tts_backend == "powershell":
            subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Add-Type -AssemblyName System.Speech; "
                    "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                    "$t=[Console]::In.ReadToEnd(); $s.Speak($t);",
                ],
                input=text,
                text=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=self.tts_timeout_sec,
            )

    def _enqueue_tts(self, text: str) -> None:
        if not self.tts_enabled:
            return
        if not self._tts_backend:
            return
        now = time.time()
        if (now - self._tts_last_ts) < self.tts_cooldown_sec:
            return
        self._tts_last_ts = now
        cleaned = re.sub(r"\s+", " ", text).strip()
        if not cleaned:
            return
        if len(cleaned) > self.tts_max_chars:
            cleaned = cleaned[: self.tts_max_chars] + "..."
        if self._tts_queue.full():
            try:
                self._tts_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._tts_queue.put_nowait(cleaned)
        except queue.Full:
            pass

    def _should_call_dify(self, text: str) -> bool:
        if not self.dify_enabled:
            self._log_dify_skip("disabled")
            return False
        if not self.dify_api_key:
            self._log_dify_skip("missing_api_key")
            return False
        text = text.strip()
        if len(text) < self.dify_min_text_len:
            self._log_dify_skip(f"too_short(len={len(text)})")
            return False
        # 过滤明显垃圾文本，避免把乱码/多语言噪声丢给 Dify
        if "<unk>" in text.lower():
            self._log_dify_skip("unk")
            return False
        zh_cnt = sum(1 for c in text if "\u4e00" <= c <= "\u9fff")
        useful_len = max(1, len(re.sub(r"\s+", "", text)))
        zh_ratio = zh_cnt / useful_len
        if zh_cnt == 0 or zh_ratio < self.dify_min_zh_ratio:
            self._log_dify_skip(f"zh_ratio={zh_ratio:.2f}")
            return False
        now = time.time()
        if (now - self._dify_last_call_ts) < self.dify_cooldown_sec:
            self._log_dify_skip("cooldown")
            return False
        self._dify_last_call_ts = now
        return True

    def _log_dify_skip(self, reason: str) -> None:
        now = time.time()
        if (now - self._dify_last_skip_log_ts) >= self.dify_skip_log_interval_sec:
            self._log(f"[Dify] 跳过调用: {reason}")
            self._dify_last_skip_log_ts = now

    def _call_dify(self, text: str) -> Optional[str]:
        return self._call_dify_chat(text)

    def _dify_request(
        self,
        payload: dict,
        timeout_sec: float,
    ) -> tuple[Optional[dict], Optional[str]]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.dify_api_base}/chat-messages",
            data=data,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.dify_api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "curl/8.0.1",
                "Connection": "close",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                raw = resp.read().decode("utf-8", errors="ignore")
            obj = json.loads(raw) if raw else {}
            return obj if isinstance(obj, dict) else {}, None
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                body = exc.read().decode("utf-8", errors="ignore")
                if body:
                    detail = body[:300]
            except Exception:
                detail = ""
            if detail:
                return None, f"HTTP错误: {exc.code}, body={detail}"
            return None, f"HTTP错误: {exc.code}"
        except Exception as exc:
            return None, f"调用失败: {exc}"

    def _call_dify_chat(self, text: str) -> Optional[str]:
        payload = {
            "inputs": {},
            "query": text,
            "response_mode": "blocking",
            "user": self.dify_user_id,
        }
        if self._dify_conversation_id:
            payload["conversation_id"] = self._dify_conversation_id
        obj, err = self._dify_request(payload, timeout_sec=self.dify_chat_timeout_sec)
        if err:
            self._log(f"[Dify] {err}")
            return None
        conv_id = obj.get("conversation_id", "") if obj else ""
        if isinstance(conv_id, str) and conv_id:
            self._dify_conversation_id = conv_id
        ans = obj.get("answer", "") if obj else ""
        return ans.strip() if isinstance(ans, str) else None

    def _maybe_correct_text(self, text: str) -> str:
        if not self.dify_correct_enable:
            return text
        text = text.strip()
        if len(text) < 2:
            return text

        # 仅用于 ASR 文本快速纠错，不进入对话上下文，超时后直接回退原文。
        correct_prompt = (
            "你是语音识别文本纠错器。"
            "请把下面口语ASR文本纠错成自然简体中文，只输出纠错后的单行文本，不要解释，不要标点扩写。"
            f"\n文本：{text}"
        )
        payload = {
            "inputs": {},
            "query": correct_prompt,
            "response_mode": "blocking",
            "user": f"{self.dify_user_id}-asr-correct",
        }
        obj, err = self._dify_request(payload, timeout_sec=self.dify_correct_timeout_sec)
        if err:
            # 矫正失败不刷屏，不影响主流程。
            return text
        ans = obj.get("answer", "") if obj else ""
        if not isinstance(ans, str):
            return text
        corrected = ans.strip().replace("\n", " ").strip()
        if not corrected:
            return text
        # 过滤明显跑偏的长文本回复
        if len(corrected) > max(40, len(text) * 3):
            return text
        if corrected != text:
            self._log(f"[Dify] 矫正: {text} -> {corrected}")
        return corrected

    def start(self) -> bool:
        if self.is_running():
            if self.thread and self.thread.is_alive():
                self._log(f"已在运行 (pid={self.proc.pid})")
                return True
            self._log("检测到语音进程僵死，自动重启")
            self._cleanup_stale()
        missing = self._check_paths()
        if missing:
            self._log("语音依赖路径缺失：")
            for item in missing:
                self._log(f"  - {item}")
            return False
        self.command_cfg = self._load_command_cfg()
        self.stop_event.clear()
        self.last_line_time = time.time()
        cmd = self._build_asr_command()
        try:
            self.proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1,
                universal_newlines=True,
                encoding="utf-8",
                errors="ignore",
            )
        except Exception as exc:
            self._log(f"启动 ASR 失败: {exc}")
            self.proc = None
            return False
        self.thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.thread.start()
        self._start_tts_worker()
        self._log(
            f"语音桥接已启动（home/left/right/up/down/nod/shake/track/idle, pid={self.proc.pid}）"
        )
        if self.dify_enabled:
            self._log(f"[Dify] 已启用兜底对话: {self.dify_api_base}")
            if not self.dify_api_key:
                self._log("[Dify] 警告: API Key 为空，兜底对话不会生效")
        if self.tts_enabled:
            self._log("[TTS] 自动播报已开启")
        if VOICE_EXTRA_ARGS:
            self._log(f"附加参数: {VOICE_EXTRA_ARGS}")
        return True

    def stop(self) -> None:
        self.stop_event.set()
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=1.0)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
        self.proc = None
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=1.0)
        self.thread = None
        self._log("语音桥接已停止")

    def is_running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _dispatch(self, cmd: str) -> None:
        if cmd == "home":
            self.app.after(0, self.app.on_home)
        elif cmd == "look_left":
            self.app.after(0, lambda: self.app._voice_look(-15.0))
        elif cmd == "look_right":
            self.app.after(0, lambda: self.app._voice_look(15.0))
        elif cmd == "nod":
            self.app.after(0, self.app.on_nod)
        elif cmd == "shake":
            self.app.after(0, self.app.on_shake)
        elif cmd == "start_tracking":
            self.app.after(0, self.app.on_start_tracking)
        elif cmd == "stop_tracking":
            self.app.after(0, self.app.on_stop_tracking)
        elif cmd == "idle_on":
            self.app.after(0, self.app._voice_idle_on)
        elif cmd == "idle_off":
            self.app.after(0, self.app._voice_idle_off)
        elif cmd == "look_up":
            self.app.after(0, lambda: self.app._voice_pitch(10.0))
        elif cmd == "look_down":
            self.app.after(0, lambda: self.app._voice_pitch(-10.0))

    def _reader_loop(self) -> None:
        try:
            while not self.stop_event.is_set():
                if not self.proc or not self.proc.stdout:
                    break
                line = self.proc.stdout.readline()
                if not line:
                    break
                self.last_line_time = time.time()
                if VOICE_DEBUG_RAW:
                    self._log(f"ASR原始: {line.strip()}")
                text = self._extract_recognition_text(line)
                if not text:
                    continue
                self._log(f"识别: {text}")
                cmd = self._parse_action(text)
                if not cmd:
                    text_for_chat = self._maybe_correct_text(text)
                    if self._should_call_dify(text_for_chat):
                        answer = self._call_dify_chat(text_for_chat)
                        if answer:
                            self._log(f"[Dify] {answer}")
                            self._enqueue_tts(answer)
                    continue
                if not self._should_fire(cmd):
                    continue
                self._log(f"命中: {cmd}")
                self._dispatch(cmd)
        finally:
            rc = None
            if self.proc:
                rc = self.proc.poll()
            self._log(f"ASR读取线程结束 (exit={rc})")


# ============================================================================
# Tkinter GUI
# ============================================================================

class FaceTrackingGUI(tk.Tk):
    MODE_PRESETS = {
        "gimbal_camera": {
            "label": "云台相机模式",
            "yaw_smooth": 0.90,
            "pitch_smooth": 0.85,
            "yaw_deadzone": 1.20,
            "pitch_deadzone": 1.20,
            "send_epsilon": 0.18,
            "max_speed": 35.0,
            "return_center": True,
            "hold_edge": False,
            "idle_enabled": False,
        },
        "robot_head": {
            "label": "机器人头模式",
            "yaw_smooth": 0.70,
            "pitch_smooth": 0.40,
            "yaw_deadzone": 3.00,
            "pitch_deadzone": 3.30,
            "send_epsilon": 0.50,
            "max_speed": 25.0,
            "return_center": False,
            "hold_edge": True,
            "idle_enabled": True,
        },
    }

    def __init__(
        self,
        serial_port: Optional[str] = None,
        baudrate: Optional[int] = None,
        camera_index: Optional[int] = None,
        camera_backend: str = "auto",
        detector_backend: str = "yolo",
        yolo_model_path: Optional[str] = None,
        bpu_model_path: Optional[str] = None,
        bpu_demo_script: Optional[str] = None,
        camera_width: Optional[int] = None,
        camera_height: Optional[int] = None,
        camera_fps: Optional[int] = None,
        fov_x: Optional[float] = None,
        fov_y: Optional[float] = None,
        yolo_imgsz: Optional[int] = None,
        yolo_conf: Optional[float] = None,
        enable_voice: bool = False,
        headless_track: bool = False,
    ):
        super().__init__()

        self.title("双云台人脸跟踪 GUI")
        sw = self.winfo_screenwidth()
        sh = self.winfo_screenheight()
        # 小屏也能正常调试：默认窗口与最小尺寸随屏幕自适应
        min_w = int(os.environ.get("HEAD_GUI_MIN_WIDTH", str(max(760, min(980, sw - 120)))))
        min_h = int(os.environ.get("HEAD_GUI_MIN_HEIGHT", str(max(520, min(680, sh - 120)))))
        win_w = int(os.environ.get("HEAD_GUI_WIDTH", str(max(min_w, min(1280, sw - 80)))))
        win_h = int(os.environ.get("HEAD_GUI_HEIGHT", str(max(min_h, min(860, sh - 100)))))
        self.geometry(f"{win_w}x{win_h}")
        self.minsize(min_w, min_h)
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.camera_index = int(camera_index if camera_index is not None else default_camera_index())
        self.camera_backend = (camera_backend or default_camera_backend()).lower()
        self.detector_backend = (detector_backend or default_detector_backend()).lower()
        self.yolo_model_path = yolo_model_path
        self.bpu_model_path = bpu_model_path or default_bpu_model_path()
        self.bpu_demo_script = bpu_demo_script or default_bpu_demo_script()
        self.camera_width = int(camera_width if camera_width is not None else default_camera_width())
        self.camera_height = int(camera_height if camera_height is not None else default_camera_height())
        self.camera_fps = int(camera_fps if camera_fps is not None else default_camera_fps())
        self.fov_x = float(fov_x if fov_x is not None else default_fov_x())
        self.fov_y = float(fov_y if fov_y is not None else default_fov_y())
        self.yolo_imgsz = int(yolo_imgsz if yolo_imgsz is not None else default_yolo_imgsz())
        self.yolo_conf = float(yolo_conf if yolo_conf is not None else default_yolo_conf())
        self.preview_interval_s = default_preview_interval_ms() / 1000.0
        self._last_preview_ts = 0.0
        self._last_perf_log_ts = 0.0
        self.headless_track = bool(headless_track)

        # 控制器
        self.controller = GimbalController(port=serial_port, baudrate=baudrate)
        self.camera_thread: CameraThread = None
        self.voice_bridge = VoiceCommandBridge(self)
        self.enable_voice = enable_voice

        # 状态
        self.tracking_active = False
        self.connected = False
        self.motion_active = False
        self._motion_thread: threading.Thread = None
        self._idle_after_id = None

        # UI 变量
        self.var_pitch = tk.StringVar(value="0.0°")
        self.var_yaw = tk.StringVar(value="0.0°")
        self.var_fps = tk.StringVar(value="CAP 0.0 / DET 0.0")
        self.var_status = tk.StringVar(value="未连接")
        self.var_voice_status = tk.StringVar(value="语音未启动")
        self.var_face = tk.StringVar(value="未检测")
        self.var_increment = tk.StringVar(value="2.0°")
        self.var_serial = tk.StringVar(value=self.controller.port)
        self.var_baud = tk.StringVar(value=str(self.controller.baudrate))
        self.var_yaw_smooth = tk.DoubleVar(value=self.controller.yaw_smooth_factor)
        self.var_pitch_smooth = tk.DoubleVar(value=self.controller.pitch_smooth_factor)
        self.var_yaw_deadzone = tk.DoubleVar(value=self.controller.yaw_dead_zone)
        self.var_pitch_deadzone = tk.DoubleVar(value=self.controller.pitch_dead_zone)
        self.var_send_epsilon = tk.DoubleVar(value=self.controller._send_epsilon)
        self.var_sensitivity = tk.DoubleVar(value=1.00)
        self.var_max_speed = tk.DoubleVar(value=25.0)
        self.var_nod_amplitude = tk.DoubleVar(value=8.0)
        self.var_shake_amplitude = tk.DoubleVar(value=12.0)
        self.var_mode = tk.StringVar(value="robot_head")
        self.var_return_center = tk.BooleanVar(value=True)
        self.var_hold_edge = tk.BooleanVar(value=True)
        self.var_idle_enabled = tk.BooleanVar(value=False)
        self.var_yaw_smooth_text = tk.StringVar(value=f"{self.var_yaw_smooth.get():.2f}")
        self.var_pitch_smooth_text = tk.StringVar(value=f"{self.var_pitch_smooth.get():.2f}")
        self.var_yaw_deadzone_text = tk.StringVar(value=f"{self.var_yaw_deadzone.get():.2f}°")
        self.var_pitch_deadzone_text = tk.StringVar(value=f"{self.var_pitch_deadzone.get():.2f}°")
        self.var_send_epsilon_text = tk.StringVar(value=f"{self.var_send_epsilon.get():.2f}°")
        self.var_max_speed_text = tk.StringVar(value=f"{self.var_max_speed.get():.0f}°/s")
        self.var_nod_amplitude_text = tk.StringVar(value=f"{self.var_nod_amplitude.get():.1f}°")
        self.var_shake_amplitude_text = tk.StringVar(value=f"{self.var_shake_amplitude.get():.1f}°")

        self._build_ui()
        self.apply_mode_preset(self.var_mode.get(), initial=True)
        self._start_status_poll()
        if self.enable_voice:
            self.after(300, self.on_voice_start)

    # ── UI 布局 ────────────────────────────────────────────────────────────

    def _build_ui(self):
        # 左侧：视频预览
        left = ttk.Frame(self)
        left.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        ttk.Label(left, text="视频预览", font=("Arial", 12, "bold")).pack()
        self.video_label = ttk.Label(left, text="相机加载中...", background="#1a1a1a",
                                     foreground="white", anchor=tk.CENTER)
        self.video_label.pack(fill=tk.BOTH, expand=True, pady=(0, 5))

        # 状态栏
        status_frame = ttk.Frame(left)
        status_frame.pack(fill=tk.X)
        ttk.Label(status_frame, text="PITCH:").pack(side=tk.LEFT)
        ttk.Label(status_frame, textvariable=self.var_pitch,
                  foreground="blue", font=("Arial", 11, "bold")).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(status_frame, text="YAW:").pack(side=tk.LEFT)
        ttk.Label(status_frame, textvariable=self.var_yaw,
                  foreground="blue", font=("Arial", 11, "bold")).pack(side=tk.LEFT)
        ttk.Label(status_frame, text="FPS:").pack(side=tk.LEFT, padx=(10, 0))
        ttk.Label(status_frame, textvariable=self.var_fps,
                  foreground="#555", font=("Arial", 9)).pack(side=tk.LEFT, padx=(0, 8))
        self.face_label = ttk.Label(status_frame, textvariable=self.var_face,
                  foreground="green", font=("Arial", 10, "bold"))
        self.face_label.pack(side=tk.RIGHT)

        # 右侧控制面板（可滚动，适配小分辨率屏幕）
        right_wrap = ttk.Frame(self, width=380)
        right_wrap.pack(side=tk.RIGHT, fill=tk.Y, padx=5, pady=5)
        right_wrap.pack_propagate(False)

        right_canvas = tk.Canvas(right_wrap, highlightthickness=0, borderwidth=0)
        right_scroll = ttk.Scrollbar(right_wrap, orient=tk.VERTICAL, command=right_canvas.yview)
        right_canvas.configure(yscrollcommand=right_scroll.set)
        right_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        right_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        right_inner = ttk.Frame(right_canvas)
        right_window = right_canvas.create_window((0, 0), window=right_inner, anchor="nw")

        def _sync_scroll_region(_event=None):
            right_canvas.configure(scrollregion=right_canvas.bbox("all"))

        def _sync_inner_width(event):
            right_canvas.itemconfigure(right_window, width=event.width)

        right_inner.bind("<Configure>", _sync_scroll_region)
        right_canvas.bind("<Configure>", _sync_inner_width)

        def _on_mousewheel(event):
            delta = getattr(event, "delta", 0)
            if delta:
                right_canvas.yview_scroll(int(-delta / 120), "units")

        right_canvas.bind("<Enter>", lambda _e: right_canvas.bind_all("<MouseWheel>", _on_mousewheel))
        right_canvas.bind("<Leave>", lambda _e: right_canvas.unbind_all("<MouseWheel>"))

        right = right_inner

        # ── 串口连接 ──────────────────────────────────────────────────────
        serial_frame = ttk.LabelFrame(right, text="串口连接")
        serial_frame.pack(fill=tk.X, pady=(0, 5))
        f1 = ttk.Frame(serial_frame); f1.pack(fill=tk.X, padx=5, pady=3)
        ttk.Label(f1, text="串口:").pack(side=tk.LEFT)
        ttk.Entry(f1, textvariable=self.var_serial, width=8).pack(side=tk.LEFT, padx=2)
        ttk.Label(f1, text="波特率:").pack(side=tk.LEFT)
        ttk.Entry(f1, textvariable=self.var_baud, width=8).pack(side=tk.LEFT, padx=2)
        f2 = ttk.Frame(serial_frame); f2.pack(fill=tk.X, padx=5, pady=3)
        self.btn_connect = ttk.Button(f2, text="连接", command=self.on_connect)
        self.btn_connect.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
        ttk.Button(f2, text="断开", command=self.on_disconnect).pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.status_label = ttk.Label(serial_frame, textvariable=self.var_status,
                                     foreground="gray")
        self.status_label.pack(pady=2)

        # ── 电机初始化 ──────────────────────────────────────────────────
        init_frame = ttk.LabelFrame(right, text="电机初始化")
        init_frame.pack(fill=tk.X, pady=(0, 5))
        ttk.Button(init_frame, text="清错误+使能+松刹车",
                   command=self.on_init_motors).pack(fill=tk.X, padx=5, pady=5)

        # ── 手动控制 ────────────────────────────────────────────────────
        manual_frame = ttk.LabelFrame(right, text="手动控制 (步长)")
        manual_frame.pack(fill=tk.X, pady=(0, 5))
        inc_f = ttk.Frame(manual_frame); inc_f.pack(fill=tk.X, padx=5, pady=2)
        for deg, txt in [(1.0, "1°"), (2.0, "2°"), (5.0, "5°")]:
            b = ttk.Button(inc_f, text=txt, width=4,
                           command=lambda d=deg: self._set_increment(d))
            b.pack(side=tk.LEFT, padx=2)
        ttk.Label(inc_f, textvariable=self.var_increment,
                   foreground="blue").pack(side=tk.RIGHT)

        # 方向按键
        dir_f = ttk.Frame(manual_frame)
        dir_f.pack(pady=3)
        ttk.Button(dir_f, text="← YAW",
                   command=self.on_yaw_left).pack(side=tk.LEFT, padx=3)
        ttk.Button(dir_f, text="YAW →",
                   command=self.on_yaw_right).pack(side=tk.LEFT, padx=3)
        pitch_f = ttk.Frame(manual_frame)
        pitch_f.pack(pady=3)
        ttk.Button(pitch_f, text="↑ PITCH",
                   command=self.on_pitch_up).pack(side=tk.LEFT, padx=3)
        ttk.Button(pitch_f, text="PITCH ↓",
                   command=self.on_pitch_down).pack(side=tk.LEFT, padx=3)
        gesture_f = ttk.Frame(manual_frame)
        gesture_f.pack(pady=(2, 4))
        self.btn_nod = ttk.Button(gesture_f, text="点头", command=self.on_nod)
        self.btn_nod.pack(side=tk.LEFT, padx=3)
        self.btn_shake = ttk.Button(gesture_f, text="摇头", command=self.on_shake)
        self.btn_shake.pack(side=tk.LEFT, padx=3)
        idle_f = ttk.Frame(manual_frame)
        idle_f.pack(fill=tk.X, padx=5, pady=(0, 2))
        ttk.Checkbutton(
            idle_f,
            text="待机随机动作",
            variable=self.var_idle_enabled,
            command=self._on_idle_toggled,
        ).pack(side=tk.LEFT)
        gesture_param_f = ttk.Frame(manual_frame)
        gesture_param_f.pack(fill=tk.X, padx=5, pady=(0, 4))
        ttk.Label(gesture_param_f, text="点头幅度:").grid(row=0, column=0, sticky='W', padx=2)
        ttk.Scale(
            gesture_param_f,
            from_=2.0,
            to=20.0,
            variable=self.var_nod_amplitude,
            command=self._on_nod_amplitude_changed,
        ).grid(row=0, column=1, sticky='EW')
        ttk.Label(
            gesture_param_f,
            textvariable=self.var_nod_amplitude_text,
            foreground="gray",
        ).grid(row=0, column=2, sticky='W', padx=2)
        ttk.Label(gesture_param_f, text="摇头幅度:").grid(row=1, column=0, sticky='W', padx=2, pady=(4, 0))
        ttk.Scale(
            gesture_param_f,
            from_=3.0,
            to=25.0,
            variable=self.var_shake_amplitude,
            command=self._on_shake_amplitude_changed,
        ).grid(row=1, column=1, sticky='EW', pady=(4, 0))
        ttk.Label(
            gesture_param_f,
            textvariable=self.var_shake_amplitude_text,
            foreground="gray",
        ).grid(row=1, column=2, sticky='W', padx=2, pady=(4, 0))
        gesture_param_f.columnconfigure(1, weight=1)

        # ── 自动跟踪 ────────────────────────────────────────────────────
        auto_frame = ttk.LabelFrame(right, text="自动跟踪")
        auto_frame.pack(fill=tk.X, pady=(0, 5))

        mode_frame = ttk.LabelFrame(auto_frame, text="模式切换")
        mode_frame.pack(fill=tk.X, padx=5, pady=(4, 2))
        ttk.Radiobutton(
            mode_frame,
            text="云台相机模式",
            value="gimbal_camera",
            variable=self.var_mode,
            command=self._on_mode_changed,
        ).pack(anchor='w', padx=6, pady=(2, 0))
        ttk.Radiobutton(
            mode_frame,
            text="机器人头模式",
            value="robot_head",
            variable=self.var_mode,
            command=self._on_mode_changed,
        ).pack(anchor='w', padx=6, pady=(0, 2))

        param_f = ttk.Frame(auto_frame)
        param_f.pack(fill=tk.X, padx=5, pady=2)
        ttk.Label(param_f, text="YAW 平滑:").grid(row=0, column=0, sticky='W', padx=2)
        ttk.Scale(param_f, from_=0.05, to=2.0, variable=self.var_yaw_smooth,
                  command=self._on_yaw_smooth_changed).grid(row=0, column=1, sticky='EW')
        ttk.Label(param_f, textvariable=self.var_yaw_smooth_text, foreground="gray").grid(row=0, column=2, sticky='W', padx=2)
        ttk.Label(param_f, text="PITCH 平滑:").grid(row=1, column=0, sticky='W', padx=2, pady=(4, 0))
        ttk.Scale(param_f, from_=0.05, to=2.0, variable=self.var_pitch_smooth,
                  command=self._on_pitch_smooth_changed).grid(row=1, column=1, sticky='EW', pady=(4, 0))
        ttk.Label(param_f, textvariable=self.var_pitch_smooth_text, foreground="gray").grid(row=1, column=2, sticky='W', padx=2, pady=(4, 0))
        ttk.Label(param_f, text="YAW 死区:").grid(row=2, column=0, sticky='W', padx=2, pady=(4, 0))
        ttk.Scale(param_f, from_=0.05, to=5.0, variable=self.var_yaw_deadzone,
                  command=self._on_yaw_deadzone_changed).grid(row=2, column=1, sticky='EW', pady=(4, 0))
        ttk.Label(param_f, textvariable=self.var_yaw_deadzone_text, foreground="gray").grid(row=2, column=2, sticky='W', padx=2, pady=(4, 0))
        ttk.Label(param_f, text="PITCH 死区:").grid(row=3, column=0, sticky='W', padx=2, pady=(4, 0))
        ttk.Scale(param_f, from_=0.05, to=5.0, variable=self.var_pitch_deadzone,
                  command=self._on_pitch_deadzone_changed).grid(row=3, column=1, sticky='EW', pady=(4, 0))
        ttk.Label(param_f, textvariable=self.var_pitch_deadzone_text, foreground="gray").grid(row=3, column=2, sticky='W', padx=2, pady=(4, 0))
        ttk.Label(param_f, text="速度:").grid(row=4, column=0, sticky='W', padx=2, pady=(4, 0))
        ttk.Scale(param_f, from_=5, to=120, variable=self.var_max_speed,
                  command=self._on_max_speed_changed).grid(row=4, column=1, sticky='EW', pady=(4, 0))
        ttk.Label(param_f, textvariable=self.var_max_speed_text, foreground="gray").grid(row=4, column=2, sticky='W', padx=2, pady=(4, 0))
        ttk.Label(param_f, text="最小发送角度:").grid(row=5, column=0, sticky='W', padx=2, pady=(4, 0))
        ttk.Scale(param_f, from_=0.01, to=5.0, variable=self.var_send_epsilon,
                  command=self._on_send_epsilon_changed).grid(row=5, column=1, sticky='EW', pady=(4, 0))
        ttk.Label(param_f, textvariable=self.var_send_epsilon_text, foreground="gray").grid(row=5, column=2, sticky='W', padx=2, pady=(4, 0))

        # 检测模式（仅 YOLOv8）
        mode_f = ttk.Frame(param_f)
        mode_f.grid(row=6, column=0, columnspan=3, sticky='EW', pady=(6, 0))
        ttk.Label(mode_f, text="检测: YOLOv8n-face", foreground="green").pack(side=tk.LEFT)

        # 无人脸行为模式（可叠加）
        behavior_f = ttk.Frame(param_f)
        behavior_f.grid(row=7, column=0, columnspan=3, sticky='W', pady=(6, 0))
        ttk.Checkbutton(behavior_f, text="无人脸回中",
                        variable=self.var_return_center,
                        command=self._on_behavior_changed).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Checkbutton(behavior_f, text="追边",
                        variable=self.var_hold_edge,
                        command=self._on_behavior_changed).pack(side=tk.LEFT)

        param_f.columnconfigure(1, weight=1)

        btn_f = ttk.Frame(auto_frame)
        btn_f.pack(pady=5)
        self.btn_start_track = ttk.Button(
            btn_f, text="启动人脸跟踪", command=self.on_start_tracking,
            style="Accent.TButton")
        self.btn_start_track.pack(fill=tk.X, padx=5, pady=2)
        ttk.Button(btn_f, text="停止跟踪",
                   command=self.on_stop_tracking).pack(fill=tk.X, padx=5, pady=2)

        # ── 系统控制 ────────────────────────────────────────────────────
        sys_frame = ttk.LabelFrame(right, text="系统控制")
        sys_frame.pack(fill=tk.X, pady=(0, 5))
        ttk.Button(sys_frame, text="🛑 紧急停机（刹车抱死）",
                   command=self.on_emergency_stop,
                   style="Danger.TButton").pack(fill=tk.X, padx=5, pady=3)
        ttk.Button(sys_frame, text="归中 (0, 0)",
                   command=self.on_home).pack(fill=tk.X, padx=5, pady=3)
        voice_f = ttk.LabelFrame(sys_frame, text="语音桥接(阶段3)")
        voice_f.pack(fill=tk.X, padx=5, pady=(2, 4))
        vf_btn = ttk.Frame(voice_f)
        vf_btn.pack(fill=tk.X, padx=4, pady=3)
        ttk.Button(vf_btn, text="启动语音", command=self.on_voice_start).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
        ttk.Button(vf_btn, text="停止语音", command=self.on_voice_stop).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(2, 0))
        ttk.Label(voice_f, textvariable=self.var_voice_status, foreground="gray").pack(anchor="w", padx=6, pady=(0, 3))

        # ── 日志 ────────────────────────────────────────────────────────
        log_frame = ttk.LabelFrame(right, text="实时日志")
        log_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 5))
        self.log_text = scrolledtext.ScrolledText(log_frame, height=10,
                                                   font=("Consolas", 8))
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    def _log(self, msg: str):
        """线程安全的日志写入"""
        def _append():
            self.log_text.insert(tk.END, msg + "\n")
            self.log_text.see(tk.END)
        self.after(0, _append)
        print(f"[界面] {msg}")

    def _on_yaw_smooth_changed(self, value):
        v = float(value)
        self.controller.yaw_smooth_factor = v
        self.var_yaw_smooth_text.set(f"{v:.2f}")

    def _on_pitch_smooth_changed(self, value):
        v = float(value)
        self.controller.pitch_smooth_factor = v
        self.var_pitch_smooth_text.set(f"{v:.2f}")

    def _on_yaw_deadzone_changed(self, value):
        v = float(value)
        self.controller.yaw_dead_zone = v
        self.var_yaw_deadzone_text.set(f"{v:.2f}°")

    def _on_pitch_deadzone_changed(self, value):
        v = float(value)
        self.controller.pitch_dead_zone = v
        self.var_pitch_deadzone_text.set(f"{v:.2f}°")

    def _on_max_speed_changed(self, value):
        v = float(value)
        self.controller.max_speed = v
        self.var_max_speed_text.set(f"{v:.0f}°/s")

    def _on_send_epsilon_changed(self, value):
        v = float(value)
        self.controller._send_epsilon = v
        self.var_send_epsilon_text.set(f"{v:.2f}°")

    def _on_nod_amplitude_changed(self, value):
        v = float(value)
        self.var_nod_amplitude_text.set(f"{v:.1f}°")

    def _on_shake_amplitude_changed(self, value):
        v = float(value)
        self.var_shake_amplitude_text.set(f"{v:.1f}°")

    # ── 串口操作 ──────────────────────────────────────────────────────────

    def _cancel_idle_schedule(self):
        if self._idle_after_id is not None:
            try:
                self.after_cancel(self._idle_after_id)
            except Exception:
                pass
            self._idle_after_id = None

    def _schedule_idle_motion(self):
        self._cancel_idle_schedule()
        if not self.var_idle_enabled.get():
            return
        delay_ms = random.randint(3000, 6000)
        self._idle_after_id = self.after(delay_ms, self._maybe_run_idle_motion)

    def _build_idle_sequence(self):
        yaw_amp = min(25.0, max(10.0, float(self.var_shake_amplitude.get()) * 1.05))
        settle_yaw = yaw_amp * random.uniform(0.45, 0.70)
        look_time_1 = random.uniform(1.80, 2.90)
        look_time_2 = random.uniform(1.50, 2.50)
        back_time = random.uniform(1.00, 1.60)
        direction = random.choice([-1.0, 1.0])
        pitch_bias = random.uniform(-15.0, 12.0)
        pitch_follow = pitch_bias * random.uniform(0.70, 0.92)
        pitch_follow_2 = pitch_follow * random.uniform(0.70, 0.90)
        settle_pitch = pitch_follow_2 * random.uniform(0.30, 0.50)
        settle_return_yaw = random.choice([-1.0, 1.0]) * abs(settle_yaw) * random.uniform(0.18, 0.30)

        if random.random() < 0.75:
            return "待机沉思环顾", [
                (pitch_follow, direction * yaw_amp, look_time_1),
                (pitch_follow_2, -direction * settle_yaw, look_time_2),
                (settle_pitch, settle_return_yaw, back_time * 0.65),
                (0.0, 0.0, back_time * 0.55),
            ]

        second_direction = -direction if random.random() < 0.8 else direction
        second_yaw = yaw_amp * random.uniform(0.70, 1.00)
        return "待机转头思考", [
            (pitch_follow, direction * yaw_amp, look_time_1),
            (pitch_follow_2, second_direction * second_yaw, look_time_2),
            (settle_pitch, settle_return_yaw, back_time * 0.65),
            (0.0, 0.0, back_time * 0.55),
        ]

    def _maybe_run_idle_motion(self):
        self._idle_after_id = None
        if not self.var_idle_enabled.get():
            return
        if not self.connected or self.tracking_active or self.motion_active:
            self._schedule_idle_motion()
            return
        name, sequence = self._build_idle_sequence()
        self._start_gesture(name, sequence)

    def _on_idle_toggled(self):
        enabled = self.var_idle_enabled.get()
        if enabled:
            self._log("待机随机动作已开启")
            self._schedule_idle_motion()
        else:
            self._cancel_idle_schedule()
            self._log("待机随机动作已关闭")

    def on_connect(self):
        try:
            port = self.var_serial.get().strip()
            baud = int(self.var_baud.get().strip())
            self.controller.port = port
            self.controller.baudrate = baud

            # 相机线程先启动，等待它产生第一帧人脸数据
            if self.camera_thread is None or not self.camera_thread.running:
                self.camera_thread = CameraThread(
                    camera_index=self.camera_index,
                    controller=self.controller,
                    camera_backend=self.camera_backend,
                    detector_backend=self.detector_backend,
                    yolo_model_path=self.yolo_model_path,
                    bpu_model_path=self.bpu_model_path,
                    bpu_demo_script=self.bpu_demo_script,
                    frame_width=self.camera_width,
                    frame_height=self.camera_height,
                    frame_fps=self.camera_fps,
                    fov_x=self.fov_x,
                    fov_y=self.fov_y,
                    yolo_imgsz=self.yolo_imgsz,
                    yolo_conf=self.yolo_conf,
                )
                self.camera_thread.start()
                self._log(
                    f"相机线程已启动 backend={self.camera_backend} detector={self.detector_backend} index={self.camera_index} "
                    f"res={self.camera_width}x{self.camera_height}@{self.camera_fps} "
                    f"fov={self.fov_x:.1f}/{self.fov_y:.1f} "
                    f"yolo(imgsz={self.yolo_imgsz},conf={self.yolo_conf:.2f})"
                )
                # 等待相机产生第一帧（最多1秒，避免连接阶段卡顿）
                for _ in range(20):
                    time.sleep(0.05)
                    if self.camera_thread.get_latest_frame() is not None or not self.camera_thread.running:
                        break
                self._log(f"相机就绪，人脸检测={'运行中' if self.camera_thread.running else '失败'}")

            # 再连串口
            if self.controller.connect():
                self.connected = True
                self.var_status.set("已连接 " + port)
                self.status_label.configure(foreground="green")
                self._log(f"串口 {port} 连接成功")
                self.controller.start()
                if self.var_idle_enabled.get():
                    self._schedule_idle_motion()
            else:
                self.var_status.set("串口连接失败（电机不可用）")
                self.status_label.configure(foreground="orange")
                self._log(f"串口 {port} 连接失败，检查是否被其他程序占用")
        except Exception as e:
            import traceback
            self._log(f"连接异常: {e}")
            traceback.print_exc()

    def on_disconnect(self):
        self._cancel_idle_schedule()
        self.on_voice_stop()
        if self.camera_thread:
            self.camera_thread.stop()
            self.camera_thread.join(timeout=2.0)
            if self.camera_thread.is_alive():
                self._log("相机线程退出超时，继续执行断开流程")
            self.camera_thread = None
        self.controller.stop()
        self.controller.disconnect()
        self.connected = False
        self.tracking_active = False
        self.var_status.set("已断开")
        self.status_label.configure(foreground="gray")
        self.var_fps.set("CAP 0.0 / DET 0.0")
        self._log("已断开连接")

    def on_init_motors(self):
        if not self.connected:
            self._log("请先连接串口")
            return
        self._log("电机初始化中（后台执行）...")
        def _init():
            ok = self.controller.initialize_motors()
            self.controller._last_sent_yaw_target = None
            self.controller._last_sent_pitch_target = None
            self.controller._last_send_time = 0.0
            if ok:
                self.after(0, lambda: self._log("电机初始化成功"))
            else:
                self.after(0, lambda: self._log("电机初始化失败"))
        threading.Thread(target=_init, daemon=True).start()

    # ── 手动控制 ──────────────────────────────────────────────────────────

    def _set_increment(self, deg: float):
        self.controller.set_manual_increment(deg)
        self.var_increment.set(f"{deg}°")

    def on_pitch_up(self):
        self.controller.move_pitch_up()
        self._log(f"PITCH 上 {self.controller.manual_increment}°")

    def on_pitch_down(self):
        self.controller.move_pitch_down()
        self._log(f"PITCH 下 {self.controller.manual_increment}°")

    def on_yaw_left(self):
        self.controller.move_yaw_left()
        self._log(f"YAW 左 {self.controller.manual_increment}°")

    def on_yaw_right(self):
        self.controller.move_yaw_right()
        self._log(f"YAW 右 {self.controller.manual_increment}°")

    # ── 自动跟踪 ──────────────────────────────────────────────────────────

    def _set_motion_buttons_enabled(self, enabled: bool):
        state = tk.NORMAL if enabled else tk.DISABLED
        self.btn_nod.configure(state=state)
        self.btn_shake.configure(state=state)

    def _play_gesture(self, name: str, sequence, restore_tracking: bool):
        base_pitch, base_yaw = self.controller.get_target_pose()
        try:
            last_hold_s = 0.0
            for pitch_offset, yaw_offset, hold_s in sequence:
                if not self.connected:
                    break
                ok = self.controller.move_to_pose(
                    pitch_target=base_pitch + pitch_offset,
                    yaw_target=base_yaw + yaw_offset,
                )
                if not ok:
                    self.after(0, lambda: self._log(f"{name} 发送失败：控制器未激活或串口写入失败"))
                    break
                last_hold_s = hold_s
                time.sleep(hold_s)
        finally:
            if self.connected and last_hold_s > 0:
                time.sleep(min(0.35, last_hold_s * 0.5))
            self.controller.set_script_motion_active(False)
            if restore_tracking and self.connected:
                self.controller.set_tracking(True)
                self.tracking_active = True
                self.after(0, lambda: self.btn_start_track.configure(state=tk.DISABLED))
                self.after(0, lambda: self.face_label.configure(foreground="green"))
                self.after(0, lambda: self.var_face.set("跟踪中.."))
                self.after(0, lambda: self._log(f"{name} 完成，已恢复人脸跟踪"))
            else:
                self.after(0, lambda: self._log(f"{name} 完成"))
            self.motion_active = False
            self.after(0, lambda: self._set_motion_buttons_enabled(True))
            if self.connected and self.var_idle_enabled.get() and not restore_tracking:
                self.after(0, self._schedule_idle_motion)

    def _start_gesture(self, name: str, sequence):
        if not self.connected:
            self._log("请先连接串口")
            return
        if self.motion_active:
            self._log("当前已有动作在执行")
            return

        restore_tracking = self.tracking_active
        self.motion_active = True
        self._set_motion_buttons_enabled(False)
        self.controller.set_script_motion_active(True)

        if restore_tracking:
            self.controller.set_tracking(False)
            self.tracking_active = False
            self.btn_start_track.configure(state=tk.NORMAL)
            self.face_label.configure(foreground="orange")
            self.var_face.set("动作中..")
            self._log(f"{name} 开始，已临时暂停人脸跟踪")
        else:
            self._log(f"{name} 开始")

        self.controller.stop_all()
        self._motion_thread = threading.Thread(
            target=self._play_gesture,
            args=(name, sequence, restore_tracking),
            daemon=True,
        )
        self._motion_thread.start()

    def on_nod(self):
        amp = float(self.var_nod_amplitude.get())
        sequence = [
            (amp * 0.75, 0.0, 0.36),
            (-amp * 0.95, 0.0, 0.42),
            (amp * 0.45, 0.0, 0.32),
            (-amp * 0.55, 0.0, 0.34),
            (amp * 0.18, 0.0, 0.26),
            (0.0, 0.0, 0.28),
        ]
        self._start_gesture("点头", sequence)

    def on_shake(self):
        amp = float(self.var_shake_amplitude.get())
        sequence = [
            (0.0, amp, 0.24),
            (0.0, -amp * 1.6, 0.32),
            (0.0, amp * 1.2, 0.24),
            (0.0, -amp * 1.2, 0.24),
            (0.0, amp * 0.60, 0.18),
            (0.0, 0.0, 0.18),
        ]
        self._start_gesture("摇头", sequence)

    def _set_tracking_params(self, *, yaw_smooth, pitch_smooth, yaw_deadzone, pitch_deadzone,
                             send_epsilon, max_speed):
        self.var_yaw_smooth.set(yaw_smooth)
        self.var_pitch_smooth.set(pitch_smooth)
        self.var_yaw_deadzone.set(yaw_deadzone)
        self.var_pitch_deadzone.set(pitch_deadzone)
        self.var_send_epsilon.set(send_epsilon)
        self.var_max_speed.set(max_speed)

        self._on_yaw_smooth_changed(yaw_smooth)
        self._on_pitch_smooth_changed(pitch_smooth)
        self._on_yaw_deadzone_changed(yaw_deadzone)
        self._on_pitch_deadzone_changed(pitch_deadzone)
        self._on_send_epsilon_changed(send_epsilon)
        self._on_max_speed_changed(max_speed)

    def _set_behavior_flags(self, *, return_center, hold_edge, idle_enabled):
        self.var_return_center.set(return_center)
        self.var_hold_edge.set(hold_edge)
        self.var_idle_enabled.set(idle_enabled)
        self._on_behavior_changed()

        if idle_enabled and self.connected and not self.tracking_active and not self.motion_active:
            self._schedule_idle_motion()
        else:
            self._cancel_idle_schedule()

    def apply_mode_preset(self, mode_key: str, initial: bool = False):
        preset = self.MODE_PRESETS.get(mode_key)
        if not preset:
            return

        self.var_mode.set(mode_key)
        self._set_tracking_params(
            yaw_smooth=preset["yaw_smooth"],
            pitch_smooth=preset["pitch_smooth"],
            yaw_deadzone=preset["yaw_deadzone"],
            pitch_deadzone=preset["pitch_deadzone"],
            send_epsilon=preset["send_epsilon"],
            max_speed=preset["max_speed"],
        )
        self._set_behavior_flags(
            return_center=preset["return_center"],
            hold_edge=preset["hold_edge"],
            idle_enabled=preset["idle_enabled"],
        )

        if not initial:
            self._log(f"已切换到{preset['label']}")

    def _on_mode_changed(self):
        self.apply_mode_preset(self.var_mode.get(), initial=False)

    def _on_behavior_changed(self):
        """切换无人脸行为模式"""
        self.controller.set_no_face_behavior(
            self.var_return_center.get(),
            self.var_hold_edge.get()
        )
        modes = []
        if self.var_return_center.get(): modes.append("回中")
        if self.var_hold_edge.get(): modes.append("追边")
        self._log(f"无人脸模式: {', '.join(modes) if modes else '无'}")

    def on_start_tracking(self):
        if not self.connected:
            self._log("请先连接串口")
            return
        self._cancel_idle_schedule()
        self.tracking_active = True
        self.controller.set_tracking(True)
        self.btn_start_track.configure(state=tk.DISABLED)
        self._log("人脸跟踪已启动")
        self.var_face.set("跟踪中...")
        self.face_label.configure(foreground="green")

    def on_stop_tracking(self):
        try:
            self.tracking_active = False
            self.controller.set_tracking(False)
            self.controller.stop_all()
        except Exception as e:
            print(f"[错误] 停止跟踪异常: {e}")
        self.btn_start_track.configure(state=tk.NORMAL)
        self._log("人脸跟踪已停止")
        self.var_face.set("已停止")
        self.face_label.configure(foreground="gray")
        if self.connected and self.var_idle_enabled.get() and not self.motion_active:
            self._schedule_idle_motion()

    # ── 系统控制 ──────────────────────────────────────────────────────────

    def on_emergency_stop(self):
        try:
            self._cancel_idle_schedule()
            self.motion_active = False
            self.controller.emergency_stop()
        except Exception as e:
            print(f"[错误] 紧急停机异常: {e}")
        if self.tracking_active:
            self.on_stop_tracking()
        self._log("!! 紧急停机：已停止输出，并执行抱闸 + 失能 !!")

    def on_home(self):
        try:
            if self.motion_active:
                self._log("当前有动作执行，先等待动作结束")
                return
            if self.tracking_active:
                self.on_stop_tracking()
            self.controller.go_home()
        except Exception as e:
            print(f"[错误] 归中异常: {e}")
        self._log("云台归中 (0, 0)")
        if self.connected and self.var_idle_enabled.get() and not self.motion_active:
            self._schedule_idle_motion()

    # ── 语音桥接（阶段3）──────────────────────────────────────────────

    def _voice_look(self, yaw_delta: float):
        if not self.connected:
            self._log("语音命中但串口未连接，已忽略")
            return
        try:
            pitch, yaw = self.controller.get_target_pose()
            self.controller.move_to_pose(pitch_target=pitch, yaw_target=yaw + yaw_delta)
            direction = "左" if yaw_delta < 0 else "右"
            self._log(f"语音执行: 看{direction}")
        except Exception as exc:
            self._log(f"语音执行失败: {exc}")

    def _voice_pitch(self, pitch_delta: float):
        if not self.connected:
            self._log("语音命中但串口未连接，已忽略")
            return
        try:
            pitch, yaw = self.controller.get_target_pose()
            self.controller.move_to_pose(pitch_target=pitch + pitch_delta, yaw_target=yaw)
            action = "抬头" if pitch_delta > 0 else "低头"
            self._log(f"语音执行: {action}")
        except Exception as exc:
            self._log(f"语音执行失败: {exc}")

    def _voice_idle_on(self):
        if self.var_idle_enabled.get():
            self._log("语音执行: 待机已开启")
            return
        self.var_idle_enabled.set(True)
        self._on_idle_toggled()
        self._log("语音执行: 开始待机")

    def _voice_idle_off(self):
        if not self.var_idle_enabled.get():
            self._log("语音执行: 待机已关闭")
            return
        self.var_idle_enabled.set(False)
        self._on_idle_toggled()
        self._log("语音执行: 停止待机")

    def on_voice_start(self):
        if self.voice_bridge.start():
            self.var_voice_status.set("语音运行中（home/left/right/up/down/nod/shake/track/idle）")
        else:
            self.var_voice_status.set("语音启动失败")

    def on_voice_stop(self):
        self.voice_bridge.stop()
        self.var_voice_status.set("语音未启动")

    # ── 状态轮询 ──────────────────────────────────────────────────────────

    def _start_status_poll(self):
        """定时刷新 UI（视频 + 状态）"""
        self._update_video()
        self._update_status()
        self.after(33, self._start_status_poll)  # ~30fps

    def _update_video(self):
        """从相机线程读取帧并显示"""
        try:
            now = time.time()
            if (now - self._last_preview_ts) < self.preview_interval_s:
                return
            if self.camera_thread and self.camera_thread.running:
                if self.headless_track:
                    if self.camera_thread.face_found:
                        self.var_face.set(
                            f"检测 YAW={self.camera_thread.face_yaw:.1f}° "
                            f"PITCH={self.camera_thread.face_pitch:.1f}°"
                        )
                    else:
                        self.var_face.set("无人脸")
                    self.video_label.configure(text="Headless Track 模式：已关闭预览渲染")
                    self._last_preview_ts = now
                    return
                frame = self.camera_thread.get_latest_frame()
                if frame is not None:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    from PIL import Image, ImageTk
                    img = Image.fromarray(rgb)
                    imgtk = ImageTk.PhotoImage(img)
                    self.video_label.imgtk = imgtk
                    self.video_label.configure(image=imgtk)

                    # 更新人脸状态
                    if self.camera_thread.face_found:
                        self.var_face.set(f"检测 YAW={self.camera_thread.face_yaw:.1f}° "
                                          f"PITCH={self.camera_thread.face_pitch:.1f}°")
                    else:
                        self.var_face.set("无人脸")
                    self._last_preview_ts = now
                else:
                    pass  # 等待相机帧
        except Exception as e:
            import traceback
            traceback.print_exc()

    def _update_status(self):
        """更新云台状态显示"""
        if self.connected:
            try:
                s = self.controller.get_status()
                self.var_pitch.set(f"{s['smooth_pitch']:.1f}°")
                self.var_yaw.set(f"{s['smooth_yaw']:.1f}°")
                if s["enabled"]:
                    self.var_status.set("已使能")
                    self.status_label.configure(foreground="green")
                if self.camera_thread and self.camera_thread.running:
                    perf = self.camera_thread.get_perf_status()
                    self.var_fps.set(f"CAP {perf['capture_fps']:.1f} / DET {perf['detect_fps']:.1f}")
                    perf_log_enabled = os.environ.get("HEAD_PERF_LOG_ENABLE", "0").strip() in ("1", "true", "True", "on", "ON")
                    now = time.time()
                    if perf_log_enabled and (now - self._last_perf_log_ts) >= 2.0:
                        self._log(
                            f"[性能] backend={perf['detector_backend']} "
                            f"CAP={perf['capture_fps']:.1f}fps DET={perf['detect_fps']:.1f}fps"
                        )
                        self._last_perf_log_ts = now
            except Exception as e:
                print(f"[GUI-状态] get_status异常: {e}", flush=True)

    # ── 关闭 ─────────────────────────────────────────────────────────────

    def on_close(self):
        self._cancel_idle_schedule()
        self.voice_bridge.stop()
        if self.camera_thread:
            self.camera_thread.stop()
            self.camera_thread.join(timeout=2.0)
            self.camera_thread = None
        self.controller.stop()
        self.controller.disconnect()
        self.destroy()


# ============================================================================
# 入口
# ============================================================================

if __name__ == "__main__":
    def excepthook(type, value, tb):
        import traceback
        traceback.print_exception(type, value, tb)
        print(f"\n[FATAL] 未捕获异常: {type.__name__}: {value}")

    sys.excepthook = excepthook

    parser = argparse.ArgumentParser(description="双云台人脸跟踪 GUI")
    parser.add_argument("--serial-port", default=default_serial_port(), help="串口，如 COM6 或 /dev/ttyUSB0")
    parser.add_argument("--baudrate", type=int, default=default_baudrate(), help="串口波特率")
    parser.add_argument("--camera-index", type=int, default=default_camera_index(), help="OpenCV 相机索引")
    parser.add_argument(
        "--camera-backend",
        default=default_camera_backend(),
        choices=["auto", "opencv", "orbbec"],
        help="相机后端：auto/orbbec/opencv",
    )
    parser.add_argument(
        "--detector-backend",
        default=default_detector_backend(),
        choices=["yolo", "bpu"],
        help="检测后端：yolo(默认)/bpu(预留接入)",
    )
    parser.add_argument("--camera-width", type=int, default=default_camera_width(), help="相机宽度")
    parser.add_argument("--camera-height", type=int, default=default_camera_height(), help="相机高度")
    parser.add_argument("--camera-fps", type=int, default=default_camera_fps(), help="相机帧率")
    parser.add_argument("--fov-x", type=float, default=default_fov_x(), help="水平视场角（度）")
    parser.add_argument("--fov-y", type=float, default=default_fov_y(), help="垂直视场角（度）")
    parser.add_argument("--yolo-imgsz", type=int, default=default_yolo_imgsz(), help="YOLO 输入尺寸")
    parser.add_argument("--yolo-conf", type=float, default=default_yolo_conf(), help="YOLO 置信度阈值")
    parser.add_argument("--yolo-model", default=None, help="YOLO 人脸模型路径")
    parser.add_argument("--bpu-model", default=default_bpu_model_path(), help="BPU 检测模型路径（.hbm）")
    parser.add_argument("--bpu-demo-script", default=default_bpu_demo_script(), help="官方 BPU demo 脚本路径")
    parser.add_argument("--enable-voice", action="store_true", help="启动后自动开启语音桥接（阶段1）")
    parser.add_argument("--enable-dify", action="store_true", help="启用规则未命中时的 Dify 对话兜底")
    parser.add_argument("--dify-api-base", default=DIFY_API_BASE, help="Dify API 基础地址")
    parser.add_argument("--dify-api-key", default=DIFY_API_KEY, help="Dify API Key")
    parser.add_argument("--dify-user-id", default=DIFY_USER_ID, help="Dify user 字段")
    parser.add_argument("--enable-tts", action="store_true", help="启用 Dify 回复自动语音播报")
    parser.add_argument(
        "--headless-track",
        action="store_true",
        default=default_headless_track(),
        help="关闭视频预览渲染，仅保留检测+控制（提升板端实时性）",
    )
    args = parser.parse_args()

    print("=" * 50)
    print("双云台人脸跟踪 GUI")
    print(
        f"serial={args.serial_port} baud={args.baudrate} "
        f"backend={args.camera_backend} detector={args.detector_backend} cam_index={args.camera_index}"
    )
    print(
        f"res={args.camera_width}x{args.camera_height}@{args.camera_fps} "
        f"fov={args.fov_x:.1f}/{args.fov_y:.1f} "
        f"yolo(imgsz={args.yolo_imgsz},conf={args.yolo_conf:.2f})"
    )
    if args.yolo_model:
        print(f"yolo_model={args.yolo_model}")
    if args.detector_backend == "bpu":
        print(f"bpu_model={args.bpu_model}")
        print(f"bpu_demo_script={args.bpu_demo_script}")
    print(f"voice_bridge={'on' if args.enable_voice else 'off'}")
    print(f"headless_track={'on' if args.headless_track else 'off'}")
    print(f"dify_fallback={'on' if args.enable_dify else 'off'}")
    print(f"tts={'on' if args.enable_tts else 'off'}")
    print("MG4010E(ID=1) ±45° + MG4010E(ID=2) ±90°")
    print("=" * 50)

    # 运行时覆盖 Dify 配置（优先命令行参数）
    if args.enable_dify:
        globals()["DIFY_ENABLE"] = True
    if args.enable_tts:
        globals()["TTS_ENABLE"] = True
    globals()["DIFY_API_BASE"] = args.dify_api_base.rstrip("/")
    globals()["DIFY_API_KEY"] = args.dify_api_key.strip()
    globals()["DIFY_USER_ID"] = args.dify_user_id.strip() or "robot-head-001"

    app = FaceTrackingGUI(
        serial_port=args.serial_port,
        baudrate=args.baudrate,
        camera_index=args.camera_index,
        camera_backend=args.camera_backend,
        detector_backend=args.detector_backend,
        yolo_model_path=args.yolo_model,
        bpu_model_path=args.bpu_model,
        bpu_demo_script=args.bpu_demo_script,
        camera_width=args.camera_width,
        camera_height=args.camera_height,
        camera_fps=args.camera_fps,
        fov_x=args.fov_x,
        fov_y=args.fov_y,
        yolo_imgsz=args.yolo_imgsz,
        yolo_conf=args.yolo_conf,
        enable_voice=args.enable_voice,
        headless_track=args.headless_track,
    )
    app.mainloop()
