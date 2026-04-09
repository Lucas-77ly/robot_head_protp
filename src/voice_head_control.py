#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""稳定版语音控制机器人头。

链路：
麦克风实时识别 -> 命令词匹配 -> 动作队列 -> 双轴头部执行

增强点：
- ASR 读取线程与动作执行线程解耦，避免执行动作时阻塞识别流
- ASR 进程异常退出时自动重启
- 命令冷却 + 队列限流，减少重复触发与卡顿
- 命令容错规则抽成 JSON 配置，方便现场调参与维护
"""

from __future__ import annotations

import json
import os
import queue
import re
import signal
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import serial

FRAME_HEAD = 0x3E

SHERPA_BIN = os.environ.get(
    "SHERPA_BIN",
    "/home/sunrise/Desktop/sherpa-onnx/build/bin/sherpa-onnx-vad-microphone-offline-asr",
)
VAD_MODEL_PATH = os.environ.get(
    "VAD_MODEL_PATH",
    "/home/sunrise/Desktop/sherpa-onnx/models/vad/silero_vad.onnx",
)
MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    "/home/sunrise/Downloads/omnilingual-asr-models/"
    "sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12/model.int8.onnx",
)
TOKENS_PATH = os.environ.get(
    "TOKENS_PATH",
    "/home/sunrise/Downloads/omnilingual-asr-models/"
    "sherpa-onnx-omnilingual-asr-1600-languages-300M-ctc-int8-2025-11-12/tokens.txt",
)

SERIAL_PORT = os.environ.get("HEAD_SERIAL_PORT", "/dev/ttyUSB0")
BAUDRATE = int(os.environ.get("HEAD_BAUDRATE", "115200"))
MAX_SPEED = float(os.environ.get("HEAD_MAX_SPEED", "25.0"))
COMMAND_COOLDOWN = float(os.environ.get("COMMAND_COOLDOWN", "1.5"))

# ASR 稳定性参数
ASR_STALL_TIMEOUT = float(os.environ.get("ASR_STALL_TIMEOUT", "0"))
ASR_RESTART_BACKOFF = float(os.environ.get("ASR_RESTART_BACKOFF", "1.0"))
ASR_MIN_RESTART_INTERVAL = float(os.environ.get("ASR_MIN_RESTART_INTERVAL", "20.0"))

PITCH_ID = 1
YAW_ID = 2
PITCH_LIMIT = 45.0
YAW_LIMIT = 90.0

VAD_THRESHOLD = 0.4
MIN_SPEECH_DURATION = 0.25
MIN_SILENCE_DURATION = 0.5
NUM_THREADS = 2

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CMD_CFG_PATH = PROJECT_ROOT / "config" / "voice_command_map.json"
COMMAND_CONFIG_PATH = Path(os.environ.get("VOICE_COMMAND_CONFIG", str(DEFAULT_CMD_CFG_PATH)))

DEFAULT_COMMAND_CONFIG = {
    "replacements": {
        "还始": "开始",
        "还是": "开始",
        "请止": "停止",
        "平止": "停止",
        "停只": "停止",
        "管闭": "关闭",
        "环闭": "关闭",
        "关逼": "关闭",
        "关毕": "关闭",
        "带机": "待机",
        "代机": "待机",
        "待极": "待机",
        "带极": "待机",
        "待计": "待机",
        "待记": "待机",
        "待季": "待机",
        "代计": "待机",
        "代季": "待机",
        "代忌": "待机",
        "待忌": "待机",
        "大机": "待机",
        "大鸡": "待机",
        "大二期": "待机",
        "跟东": "跟踪",
        "更中": "更踪",
        "很踪": "跟踪",
        "更重": "跟重",
    },
    "direct_any": {
        "nod": ["点头", "脚头", "交头", "脸头"],
        "shake": ["摇头"],
        "home": ["归中", "回中", "各去中", "归钟", "归终", "归众", "归种"],
        "look_left": ["看左", "左边", "向左"],
        "look_right": ["看右", "右边", "向右"],
        "look_up": ["抬头"],
        "look_down": ["低头"],
    },
    "groups": {
        "start_like": ["开始", "开启", "打开"],
        "stop_like": ["停止", "关闭", "结束", "退出"],
        "tracking_like": ["跟踪", "更踪", "更总", "跟重", "追踪", "追总", "跟总", "更宗"],
        "idle_like": ["待机", "休眠", "发呆", "思考"],
        "idle_noisy_like": ["待机", "大机", "大鸡", "代机", "待计", "待记"],
        "idle_off_hints": ["关闭", "停止", "别", "不要"],
        "idle_on_hints": ["开始", "开启", "打开"],
        "tracking_off_hints": ["关闭", "停止", "别", "不要", "取消"],
        "tracking_on_hints": ["开始", "开启", "打开"],
    },
    "exact": {
        "start_tracking": ["跟踪", "开始跟", "开始追踪", "开始跟踪"],
        "stop_tracking": ["停跟踪", "别跟了", "停止跟", "停止跟踪"],
        "idle_on": ["待机", "开始发呆", "开始思考"],
        "idle_off": ["停止待机", "别待机", "停止发呆", "停止思考"],
    },
}

LAST_CMD: Optional[str] = None
LAST_CMD_TIME = 0.0
CMD_CFG = json.loads(json.dumps(DEFAULT_COMMAND_CONFIG, ensure_ascii=False))

RUNNING = threading.Event()
RUNNING.set()


def sum_checksum(data: bytes) -> int:
    return sum(data) & 0xFF


def build_frame(motor_id: int, cmd: int, payload: bytes = b"") -> bytes:
    frame = struct.pack(
        "BBBBB",
        FRAME_HEAD,
        cmd,
        motor_id,
        len(payload),
        (FRAME_HEAD + cmd + motor_id + len(payload)) & 0xFF,
    )
    if payload:
        frame += payload + struct.pack("B", sum_checksum(payload))
    return frame


class MGMotor:
    def __init__(self, serial_obj, motor_id: int, name: str, min_angle: float, max_angle: float):
        self.serial = serial_obj
        self.motor_id = motor_id
        self.name = name
        self.min_angle = min_angle
        self.max_angle = max_angle

    def _send(self, frame: bytes, wait: float = 0.1) -> bytes:
        if self.serial is None or not self.serial.is_open:
            return b""
        self.serial.write(frame)
        self.serial.flush()
        time.sleep(wait)
        try:
            return self.serial.read(20)
        except Exception:
            return b""

    def _send_noread(self, frame: bytes) -> None:
        if self.serial is None or not self.serial.is_open:
            return
        self.serial.write(frame)
        self.serial.flush()

    def clear_error(self) -> None:
        self._send(build_frame(self.motor_id, 0x9B), wait=0.2)

    def enable(self) -> None:
        self._send(build_frame(self.motor_id, 0x88), wait=0.2)

    def release_brake(self) -> None:
        self._send(build_frame(self.motor_id, 0x8C, bytes([0x01])), wait=0.1)

    def apply_brake(self) -> None:
        self._send(build_frame(self.motor_id, 0x8C, bytes([0x00])), wait=0.1)

    def disable(self) -> None:
        self._send(build_frame(self.motor_id, 0x80), wait=0.1)

    def stop(self) -> None:
        self._send(build_frame(self.motor_id, 0x81), wait=0.05)

    def send_position(self, target_deg: float, max_speed_dps: float = MAX_SPEED) -> None:
        clamped = max(self.min_angle, min(self.max_angle, target_deg))
        angle_ticks = int(clamped * 1000)
        speed_ticks = int(max_speed_dps * 1000)
        payload = struct.pack("<q", angle_ticks) + struct.pack("<I", speed_ticks)
        self._send_noread(build_frame(self.motor_id, 0xA4, payload))


class HeadController:
    def __init__(self, port: str = SERIAL_PORT, baudrate: int = BAUDRATE):
        self.port = port
        self.baudrate = baudrate
        self.serial = None
        self.pitch: Optional[MGMotor] = None
        self.yaw: Optional[MGMotor] = None
        self.pitch_target = 0.0
        self.yaw_target = 0.0
        self.tracking_enabled = False
        self.idle_enabled = False

    def connect(self) -> bool:
        try:
            self.serial = serial.Serial(self.port, self.baudrate, timeout=0.02)
            self.pitch = MGMotor(self.serial, PITCH_ID, "PITCH", -PITCH_LIMIT, PITCH_LIMIT)
            self.yaw = MGMotor(self.serial, YAW_ID, "YAW", -YAW_LIMIT, YAW_LIMIT)
            return True
        except Exception as exc:
            print(f"❌ 串口连接失败: {exc}")
            return False

    def disconnect(self) -> None:
        try:
            self.stop_all()
            if self.pitch:
                self.pitch.apply_brake()
                self.pitch.disable()
            if self.yaw:
                self.yaw.apply_brake()
                self.yaw.disable()
        except Exception:
            pass
        try:
            if self.serial and self.serial.is_open:
                self.serial.close()
        except Exception:
            pass

    def initialize(self) -> bool:
        if not self.pitch or not self.yaw:
            return False
        try:
            for motor in (self.pitch, self.yaw):
                motor.clear_error()
                motor.enable()
                motor.release_brake()
            print("✅ 双轴电机初始化完成")
            return True
        except Exception as exc:
            print(f"❌ 电机初始化失败: {exc}")
            return False

    def stop_all(self) -> None:
        if self.pitch:
            self.pitch.stop()
        if self.yaw:
            self.yaw.stop()

    def move_to_pose(self, pitch_target: Optional[float] = None, yaw_target: Optional[float] = None, hold: float = 0.0) -> None:
        if pitch_target is not None and self.pitch:
            self.pitch_target = max(-PITCH_LIMIT, min(PITCH_LIMIT, pitch_target))
            self.pitch.send_position(self.pitch_target, MAX_SPEED)
        if yaw_target is not None and self.yaw:
            self.yaw_target = max(-YAW_LIMIT, min(YAW_LIMIT, yaw_target))
            self.yaw.send_position(self.yaw_target, MAX_SPEED)
        if hold > 0:
            time.sleep(hold)

    def home(self) -> None:
        self.move_to_pose(0.0, 0.0, hold=0.5)
        print("🤖 执行动作: 归中")

    def nod(self, amp: float = 8.0) -> None:
        base_pitch = self.pitch_target
        sequence = [
            (base_pitch + amp * 0.75, 0.30),
            (base_pitch - amp * 0.95, 0.38),
            (base_pitch + amp * 0.45, 0.28),
            (base_pitch, 0.30),
        ]
        for pitch_target, hold in sequence:
            self.move_to_pose(pitch_target=pitch_target, hold=hold)
        print("🤖 执行动作: 点头")

    def shake(self, amp: float = 12.0) -> None:
        base_yaw = self.yaw_target
        sequence = [
            (base_yaw + amp, 0.22),
            (base_yaw - amp * 1.3, 0.28),
            (base_yaw + amp * 1.1, 0.22),
            (base_yaw, 0.25),
        ]
        for yaw_target, hold in sequence:
            self.move_to_pose(yaw_target=yaw_target, hold=hold)
        print("🤖 执行动作: 摇头")

    def look_left(self) -> None:
        self.move_to_pose(yaw_target=self.yaw_target + 15.0, hold=0.25)
        print("🤖 执行动作: 看左边")

    def look_right(self) -> None:
        self.move_to_pose(yaw_target=self.yaw_target - 15.0, hold=0.25)
        print("🤖 执行动作: 看右边")

    def look_up(self) -> None:
        self.move_to_pose(pitch_target=self.pitch_target + 10.0, hold=0.25)
        print("🤖 执行动作: 抬头")

    def look_down(self) -> None:
        self.move_to_pose(pitch_target=self.pitch_target - 10.0, hold=0.25)
        print("🤖 执行动作: 低头")

    def start_tracking(self) -> None:
        self.tracking_enabled = True
        print("🤖 状态切换: 开始跟踪")

    def stop_tracking(self) -> None:
        self.tracking_enabled = False
        print("🤖 状态切换: 停止跟踪")

    def idle_on(self) -> None:
        self.idle_enabled = True
        print("🤖 状态切换: 开始待机")

    def idle_off(self) -> None:
        self.idle_enabled = False
        print("🤖 状态切换: 停止待机")


def check_paths() -> None:
    required = {
        "SHERPA_BIN": SHERPA_BIN,
        "VAD_MODEL_PATH": VAD_MODEL_PATH,
        "MODEL_PATH": MODEL_PATH,
        "TOKENS_PATH": TOKENS_PATH,
    }
    missing = [f"{name}: {path}" for name, path in required.items() if not os.path.exists(path)]
    if missing:
        print("❌ 以下文件不存在，请检查路径：")
        for item in missing:
            print(f"   - {item}")
        sys.exit(1)
    print("✅ 语音识别相关路径检查通过")


def load_command_config() -> dict:
    cfg = json.loads(json.dumps(DEFAULT_COMMAND_CONFIG, ensure_ascii=False))
    if COMMAND_CONFIG_PATH.exists():
        try:
            user_cfg = json.loads(COMMAND_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(user_cfg, dict):
                cfg.update({k: v for k, v in user_cfg.items() if isinstance(v, (dict, list))})
            print(f"✅ 已加载命令配置: {COMMAND_CONFIG_PATH}")
        except Exception as exc:
            print(f"⚠️ 命令配置加载失败，使用默认配置: {exc}")
    else:
        print(f"⚠️ 未找到命令配置，使用默认配置: {COMMAND_CONFIG_PATH}")
    return cfg


def normalize_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r"\s+", "", text)
    text = re.sub(r"<[^>]*>", "", text)
    return text


def apply_replacements(text: str) -> str:
    rep = CMD_CFG.get("replacements", {})
    if not isinstance(rep, dict):
        return text
    normalized = text
    for src, dst in rep.items():
        normalized = normalized.replace(str(src), str(dst))
    return normalized


def extract_recognition_text(line: str) -> Optional[str]:
    line = line.strip()
    if not line:
        return None
    if re.match(r"^\d+:\s+", line):
        return line.split(": ", 1)[1].strip()
    return None


def _contains_any(text: str, keywords: list) -> bool:
    return isinstance(keywords, list) and any(str(k) in text for k in keywords)


def parse_command(text: str) -> Optional[str]:
    t = apply_replacements(normalize_text(text))
    if not t:
        return None

    exact = CMD_CFG.get("exact", {}) if isinstance(CMD_CFG.get("exact", {}), dict) else {}
    if t in exact.get("idle_off", []):
        return "idle_off"
    if t in exact.get("stop_tracking", []):
        return "stop_tracking"
    if t in exact.get("idle_on", []):
        return "idle_on"
    if t in exact.get("start_tracking", []):
        return "start_tracking"

    groups = CMD_CFG.get("groups", {}) if isinstance(CMD_CFG.get("groups", {}), dict) else {}
    start_like = groups.get("start_like", [])
    stop_like = groups.get("stop_like", [])
    tracking_like = groups.get("tracking_like", [])
    idle_like = groups.get("idle_like", [])

    tracking_off_hints = groups.get("tracking_off_hints", stop_like)
    tracking_on_hints = groups.get("tracking_on_hints", start_like)
    idle_off_hints = groups.get("idle_off_hints", stop_like)
    idle_on_hints = groups.get("idle_on_hints", start_like)
    idle_noisy_like = groups.get("idle_noisy_like", [])

    has_tracking = _contains_any(t, tracking_like)
    has_idle = _contains_any(t, idle_like) or _contains_any(t, idle_noisy_like)
    has_stop = _contains_any(t, stop_like)
    has_start = _contains_any(t, start_like)

    if has_tracking:
        if _contains_any(t, tracking_off_hints) or has_stop:
            return "stop_tracking"
        if _contains_any(t, tracking_on_hints) or has_start:
            return "start_tracking"

    if has_idle:
        if _contains_any(t, idle_off_hints) or has_stop:
            return "idle_off"
        if _contains_any(t, idle_on_hints) or has_start:
            return "idle_on"

    direct_any = CMD_CFG.get("direct_any", {})
    if isinstance(direct_any, dict):
        for cmd_name, keywords in direct_any.items():
            if _contains_any(t, keywords):
                return cmd_name
    return None


def should_execute(cmd: str) -> bool:
    global LAST_CMD, LAST_CMD_TIME
    now = time.time()
    if cmd == LAST_CMD and (now - LAST_CMD_TIME) < COMMAND_COOLDOWN:
        return False
    LAST_CMD = cmd
    LAST_CMD_TIME = now
    return True


def execute_command(controller: HeadController, cmd: str) -> None:
    if cmd == "nod":
        controller.nod()
    elif cmd == "shake":
        controller.shake()
    elif cmd == "home":
        controller.home()
    elif cmd == "start_tracking":
        controller.start_tracking()
    elif cmd == "stop_tracking":
        controller.stop_tracking()
    elif cmd == "idle_on":
        controller.idle_on()
    elif cmd == "idle_off":
        controller.idle_off()
    elif cmd == "look_left":
        controller.look_left()
    elif cmd == "look_right":
        controller.look_right()
    elif cmd == "look_up":
        controller.look_up()
    elif cmd == "look_down":
        controller.look_down()


def build_asr_command() -> list[str]:
    return [
        SHERPA_BIN,
        f"--silero-vad-model={VAD_MODEL_PATH}",
        f"--omnilingual-asr-model={MODEL_PATH}",
        f"--tokens={TOKENS_PATH}",
        f"--num-threads={NUM_THREADS}",
        f"--silero-vad-threshold={VAD_THRESHOLD}",
        f"--silero-vad-min-speech-duration={MIN_SPEECH_DURATION}",
        f"--silero-vad-min-silence-duration={MIN_SILENCE_DURATION}",
    ]


def start_asr_process() -> subprocess.Popen:
    cmd = build_asr_command()
    print("🔁 启动 ASR 进程...")
    return subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
        universal_newlines=True,
        encoding="utf-8",
        errors="ignore",
    )


def stop_asr_process(proc: Optional[subprocess.Popen]) -> None:
    if not proc:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=1)
        except Exception:
            proc.kill()


def asr_reader_loop(proc: subprocess.Popen, recognized_queue: queue.Queue, stop_event: threading.Event, heartbeat: dict) -> None:
    try:
        while not stop_event.is_set():
            line = proc.stdout.readline()
            if not line:
                break
            heartbeat["ts"] = time.time()
            text = extract_recognition_text(line)
            if not text:
                continue
            try:
                recognized_queue.put_nowait(text)
            except queue.Full:
                try:
                    recognized_queue.get_nowait()
                except queue.Empty:
                    pass
                try:
                    recognized_queue.put_nowait(text)
                except queue.Full:
                    pass
    except Exception as exc:
        print(f"⚠️ ASR 读取线程异常: {exc}")


def command_worker_loop(controller: HeadController, command_queue: queue.Queue, stop_event: threading.Event) -> None:
    while not stop_event.is_set():
        try:
            cmd_name = command_queue.get(timeout=0.2)
        except queue.Empty:
            continue
        try:
            execute_command(controller, cmd_name)
        except Exception as exc:
            print(f"⚠️ 命令执行异常: {exc}")
        finally:
            command_queue.task_done()


def signal_handler(sig, frame) -> None:
    print("\n\n🛑 正在停止语音控制...")
    RUNNING.clear()


def main() -> None:
    global CMD_CFG
    signal.signal(signal.SIGINT, signal_handler)
    check_paths()
    CMD_CFG = load_command_config()

    controller = HeadController()
    if not controller.connect():
        sys.exit(1)
    if not controller.initialize():
        controller.disconnect()
        sys.exit(1)

    recognized_queue: queue.Queue[str] = queue.Queue(maxsize=16)
    command_queue: queue.Queue[str] = queue.Queue(maxsize=16)
    stop_event = threading.Event()

    cmd_thread = threading.Thread(
        target=command_worker_loop,
        args=(controller, command_queue, stop_event),
        daemon=True,
    )
    cmd_thread.start()

    print("=" * 60)
    print("🎤 语音控制机器人头已启动")
    print(f"   - 串口: {SERIAL_PORT} @ {BAUDRATE}")
    print(f"   - VAD阈值: {VAD_THRESHOLD}")
    print(f"   - 线程数: {NUM_THREADS}")
    print(f"   - 命令配置: {COMMAND_CONFIG_PATH}")
    if ASR_STALL_TIMEOUT > 0:
        print(f"   - 无输出重启阈值: {ASR_STALL_TIMEOUT:.0f}s")
        print(f"   - 最短重启间隔: {ASR_MIN_RESTART_INTERVAL:.0f}s")
    else:
        print("   - 无输出重启阈值: 关闭（静音不重启）")
    print("   - 说出命令词即可控制头部，按 Ctrl+C 停止")
    print("=" * 60)

    proc: Optional[subprocess.Popen] = None
    reader_thread: Optional[threading.Thread] = None
    heartbeat = {"ts": time.time()}
    last_restart_ts = 0.0

    def restart_asr(reason: str) -> tuple[subprocess.Popen, threading.Thread]:
        nonlocal proc, reader_thread, last_restart_ts
        print(f"⚠️ ASR重启: {reason}")
        restart_asr.reader_stop_event.set()
        stop_event_reader = threading.Event()
        stop_asr_process(proc)
        time.sleep(ASR_RESTART_BACKOFF)

        proc = start_asr_process()
        heartbeat["ts"] = time.time()
        last_restart_ts = heartbeat["ts"]

        restart_asr.reader_stop_event = stop_event_reader
        reader_thread = threading.Thread(
            target=asr_reader_loop,
            args=(proc, recognized_queue, stop_event_reader, heartbeat),
            daemon=True,
        )
        reader_thread.start()
        return proc, reader_thread

    restart_asr.reader_stop_event = threading.Event()

    try:
        proc, reader_thread = restart_asr("initial")

        while RUNNING.is_set():
            try:
                while True:
                    text = recognized_queue.get_nowait()
                    print(f"📝 识别文本: {text}")
                    cmd_name = parse_command(text)
                    if not cmd_name:
                        continue
                    print(f"🎯 命令命中: {cmd_name}")
                    if not should_execute(cmd_name):
                        print("⏭️  命令冷却中，已忽略重复触发")
                        continue
                    try:
                        command_queue.put_nowait(cmd_name)
                    except queue.Full:
                        print("⚠️ 命令队列已满，丢弃本次命令")
            except queue.Empty:
                pass

            if proc and proc.poll() is not None:
                restart_asr(f"process exited with code {proc.returncode}")

            if ASR_STALL_TIMEOUT > 0 and (time.time() - heartbeat["ts"]) > ASR_STALL_TIMEOUT:
                now = time.time()
                since_restart = now - last_restart_ts
                if since_restart >= ASR_MIN_RESTART_INTERVAL:
                    restart_asr(f"no output for {ASR_STALL_TIMEOUT:.0f}s")
                else:
                    wait_for = ASR_MIN_RESTART_INTERVAL - since_restart
                    print(f"⏸️  ASR静默，暂缓重启 {wait_for:.1f}s（避免静音频繁重启）")
                    heartbeat["ts"] = now

            time.sleep(0.05)

    except Exception as exc:
        print(f"❌ 主循环异常: {exc}")
    finally:
        stop_event.set()
        try:
            restart_asr.reader_stop_event.set()
        except Exception:
            pass
        stop_asr_process(proc)
        controller.disconnect()
        print("✅ 语音控制已停止")


if __name__ == "__main__":
    main()
