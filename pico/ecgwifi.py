# 핫스팟 모드나 피코가 직접 만든 와이파이로 사용
WIFI_MODE = "AP"
AP_SSID = "ECG-Pico"
AP_PASSWORD = "12345678"
WIFI_SSID = "ecgphone"
WIFI_PASSWORD = "핫스팟 비밀번호"
USE_SENSOR = True
PORT = 8080

import asyncio
import struct
import time
import network
import hashlib
import binascii
from array import array
from machine import Pin, Timer, ADC

FS = 250
SAMPLES_PER_MSG = 125
BUF_SIZE = 512
BUF_MASK = BUF_SIZE - 1

led = Pin("LED", Pin.OUT)

if WIFI_MODE == "AP":
    wlan = network.WLAN(network.AP_IF)
    try:
        wlan.config(ssid=AP_SSID, key=AP_PASSWORD)
    except Exception:
        wlan.config(essid=AP_SSID, password=AP_PASSWORD)
    wlan.active(True)
    for _ in range(20):
        if wlan.active():
            break
        led.toggle()
        time.sleep(0.5)
    print("와이파이 생성:", AP_SSID, "/ 비밀번호:", AP_PASSWORD)
else:
    wlan = network.WLAN(network.STA_IF)
    wlan.active(True)
    try:
        wlan.config(pm=0xA11140)
    except Exception:
        pass
    print("connecting to", WIFI_SSID)
    wlan.connect(WIFI_SSID, WIFI_PASSWORD)
    for _ in range(60):
        if wlan.isconnected():
            break
        led.toggle()
        time.sleep(0.5)
    if not wlan.isconnected():
        raise RuntimeError("와이파이 연결 실패: 핫스팟 이름/비밀번호, '다른 사람의 연결 허용'을 확인하세요")
led.off()
IP = wlan.ifconfig()[0]
print("=" * 36)
print("  앱에 입력할 주소:  ws://%s:%d" % (IP, PORT))
print("=" * 36)

if USE_SENSOR:
    ecg = ADC(26)
    lo_plus = Pin(14, Pin.IN)
    lo_minus = Pin(15, Pin.IN)
    try:
        Pin("WL_GPIO1", Pin.OUT).value(1)
    except Exception:
        pass
    print("mode: AD8232 sensor")
else:
    data = array("H")
    with open("ecg_data.txt") as f:
        for line in f:
            data.append(int(line))
    N = len(data)
    print("mode: replay,", N, "samples")

# 샘플링
buf = array("H", [0] * BUF_SIZE)
head = 0
src_i = 0
leads_off = False


def tick(_t):
    global head, src_i, leads_off
    if USE_SENSOR:
        leads_off = lo_plus.value() == 1 or lo_minus.value() == 1
        if leads_off:
            v = 2048
        else:
            v = (ecg.read_u16() + ecg.read_u16() + ecg.read_u16() + ecg.read_u16()) >> 6
    else:
        v = data[src_i]
        src_i += 1
        if src_i >= N:
            src_i = 0
    buf[head & BUF_MASK] = v
    head += 1


# 웹소켓
WS_GUID = b"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
clients = 0


async def handshake(reader, writer):
    key = None
    while True:
        line = await reader.readline()
        if not line or line == b"\r\n":
            break
        if line.lower().startswith(b"sec-websocket-key:"):
            key = line.split(b":", 1)[1].strip()
    if key is None:
        writer.write(b"HTTP/1.1 400 Bad Request\r\n\r\nECG-Pico websocket server\r\n")
        await writer.drain()
        return False
    accept = binascii.b2a_base64(hashlib.sha1(key + WS_GUID).digest()).strip()
    writer.write(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
                 b"Connection: Upgrade\r\nSec-WebSocket-Accept: " + accept + b"\r\n\r\n")
    await writer.drain()
    return True


async def watch_close(reader, state):
    """클라이언트가 보내는 프레임은 내용은 무시하고, 연결 종료만 감지"""
    try:
        while True:
            hdr = await reader.read(2)
            if not hdr or len(hdr) < 2 or (hdr[0] & 0x0F) == 0x8:   # 끊김 또는 close 프레임
                break
            n = hdr[1] & 0x7F
            if n == 126:
                n = struct.unpack(">H", await reader.read(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", await reader.read(8))[0]
            await reader.read(n + (4 if hdr[1] & 0x80 else 0))
    except Exception:
        pass
    state["open"] = False


async def client_handler(reader, writer):
    global clients
    try:
        if not await handshake(reader, writer):
            return
    except Exception as e:
        print("handshake error:", e)
        return
    clients += 1
    print("app connected")
    state = {"open": True}
    asyncio.create_task(watch_close(reader, state))
    tail = head
    seq = 0
    n = 2 + 2 * SAMPLES_PER_MSG                    # 페이로드 길이 (seq + 샘플)
    if n < 126:
        HDR = 2
        frame = bytearray(HDR + n)
        frame[1] = n
    else:
        HDR = 4
        frame = bytearray(HDR + n)
        frame[1] = 126
        frame[2] = n >> 8
        frame[3] = n & 0xFF
    frame[0] = 0x82                                # FIN + 바이너리
    try:
        while state["open"]:
            if head - tail > BUF_SIZE - SAMPLES_PER_MSG:
                tail = head - SAMPLES_PER_MSG
            while head - tail >= SAMPLES_PER_MSG:
                struct.pack_into("<H", frame, HDR, seq)
                for k in range(SAMPLES_PER_MSG):
                    struct.pack_into("<H", frame, HDR + 2 + 2 * k, buf[(tail + k) & BUF_MASK])
                tail += SAMPLES_PER_MSG
                seq = (seq + 1) & 0xFFFF
                writer.write(frame)
                await writer.drain()
            await asyncio.sleep_ms(20)
    except Exception as e:
        print("send error:", e)
    clients -= 1
    print("app disconnected")
    try:
        writer.close()
        await writer.wait_closed()
    except Exception:
        pass


async def led_task():
    while True:
        if leads_off:
            led.toggle()
        else:
            led.value(1 if clients > 0 else 0)
        await asyncio.sleep_ms(120)


async def main():
    Timer(mode=Timer.PERIODIC, freq=FS, callback=tick)
    await asyncio.start_server(client_handler, "0.0.0.0", PORT)
    print("waiting for app on port", PORT)
    await led_task()


asyncio.run(main())
