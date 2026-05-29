#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Minimal MG4010E serial test.

This script bypasses GUI/camera/BPU and only sends motor protocol frames:
clear error -> enable -> release brake -> optional small motion -> home.
"""

import argparse
import struct
import time

import serial


FRAME_HEAD = 0x3E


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


def drain(ser: serial.Serial) -> bytes:
    try:
        waiting = ser.in_waiting
        if waiting > 0:
            return ser.read(waiting)
    except Exception:
        pass
    return b""


def send(ser: serial.Serial, motor_id: int, cmd: int, payload: bytes = b"", wait: float = 0.20) -> bytes:
    frame = build_frame(motor_id, cmd, payload)
    drain(ser)
    print(f"[TX] id={motor_id} cmd=0x{cmd:02X} frame={frame.hex()}", flush=True)
    ser.write(frame)
    ser.flush()
    time.sleep(wait)
    resp = drain(ser)
    print(f"[RX] id={motor_id} cmd=0x{cmd:02X} resp={resp.hex() if resp else '<empty>'}", flush=True)
    return resp


def send_position(ser: serial.Serial, motor_id: int, angle_deg: float, speed_dps: float, wait: float = 0.60):
    angle_ticks = int(angle_deg * 1000)
    speed_ticks = int(speed_dps * 1000)
    payload = struct.pack("<qI", angle_ticks, speed_ticks)
    return send(ser, motor_id, 0xA4, payload, wait=wait)


def main():
    parser = argparse.ArgumentParser(description="Minimal MG motor serial init/move test")
    parser.add_argument("--port", default="/dev/ttyUSB0")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--ids", default="1,2", help="motor ids, e.g. 1,2")
    parser.add_argument("--move", action="store_true", help="send a small motion test after release brake")
    parser.add_argument("--angle", type=float, default=8.0, help="motion test angle in degrees")
    parser.add_argument("--speed", type=float, default=20.0, help="motion speed in deg/s")
    parser.add_argument("--gap", type=float, default=0.20, help="delay between motor commands")
    parser.add_argument("--repeat-release", type=int, default=1, help="repeat release brake commands")
    args = parser.parse_args()

    motor_ids = [int(x.strip()) for x in args.ids.split(",") if x.strip()]
    print(f"[INFO] open serial port={args.port} baud={args.baud} ids={motor_ids}", flush=True)

    with serial.Serial(
        args.port,
        args.baud,
        bytesize=8,
        parity="N",
        stopbits=1,
        timeout=0.05,
    ) as ser:
        time.sleep(0.2)
        stale = drain(ser)
        if stale:
            print(f"[INFO] drained stale={stale.hex()}", flush=True)

        print("[STEP] clear error", flush=True)
        for motor_id in motor_ids:
            send(ser, motor_id, 0x9B, wait=0.30)
            time.sleep(args.gap)

        print("[STEP] enable", flush=True)
        for motor_id in motor_ids:
            send(ser, motor_id, 0x88, wait=0.30)
            time.sleep(args.gap)

        print("[STEP] release brake", flush=True)
        for idx in range(max(1, args.repeat_release)):
            if args.repeat_release > 1:
                print(f"[STEP] release brake round {idx + 1}/{args.repeat_release}", flush=True)
            for motor_id in motor_ids:
                send(ser, motor_id, 0x8C, bytes([0x01]), wait=0.30)
                time.sleep(args.gap)

        if args.move:
            print("[STEP] move test", flush=True)
            for motor_id in motor_ids:
                send_position(ser, motor_id, args.angle, args.speed)
                time.sleep(0.2)
            print("[STEP] home", flush=True)
            for motor_id in motor_ids:
                send_position(ser, motor_id, 0.0, args.speed)
                time.sleep(0.2)

    print("[DONE]", flush=True)


if __name__ == "__main__":
    main()
