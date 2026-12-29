"""
流式语音播报模块 v2（Edge-TTS + 游戏房间麦虚拟声卡 + 耳机双路同步监听 + 一键打断）

设计说明：
- 主输出通道 (mic_device)：路由至 VB-Audio CABLE Input（游戏内音频输入选 CABLE Output + 小队语音自由麦），
  队友在游戏房间麦直接听见 AI 语音，完全无需模拟游戏按键。
- 监听通道 (monitor_device)：同步播给玩家自己的耳机，避免“只有队友听见、自己没听见”且不产生麦克风回声。
- 支持 stop() 毫秒级打断（绑定 F9 热键），绝不抢五排讨论话头。
"""

from __future__ import annotations

import argparse
import asyncio
import io
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List, Optional, Tuple

import numpy as np


def list_audio_devices() -> List[Tuple[int, str, int]]:
    import sounddevice as sd

    devices = []
    print("=== 可用音频输出设备（寻找 VB-Audio CABLE Input / VoiceMeeter Input 编号）===")
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_output_channels"] > 0:
            name = str(dev["name"])
            ch = int(dev["max_output_channels"])
            devices.append((idx, name, ch))
            marker = "  <-- [虚拟声卡候选]" if any(k in name.lower() for k in ("cable input", "voicemeeter")) else ""
            print(f"[{idx:2d}] {name} (ch={ch}){marker}")
    return devices


def find_virtual_cable_device() -> Optional[int]:
    """自动查找 Windows 上已安装的 VB-Cable / VoiceMeeter 虚拟输入端设备编号。"""
    import sounddevice as sd

    # 优先 WASAPI / DirectSound 下的 CABLE Input
    candidates = []
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_output_channels"] <= 0:
            continue
        name_l = str(dev["name"]).lower()
        if "cable input" in name_l or "voicemeeter input" in name_l:
            candidates.append((idx, name_l))
    if not candidates:
        return None
    return candidates[0][0]


async def synthesize_mp3_bytes(
    text: str,
    voice: str = "zh-CN-YunxiNeural",
    rate: str = "+14%",
) -> bytes:
    """使用 Edge-TTS 快速合成中文口语语音（语速 +14% 贴合准备阶段快节奏）。"""
    import edge_tts

    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate)
    buf = io.BytesIO()
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])
    return buf.getvalue()


class DualChannelSpeaker:
    """支持【虚拟麦进游戏房间麦 + 本地耳机同步监听 + 一键打断】的线程安全播报器。"""

    def __init__(
        self,
        mic_device: Optional[int] = None,
        monitor_device: Optional[int] = None,
        voice: str = "zh-CN-YunxiNeural",
        rate: str = "+14%",
        mic_gain: float = 1.0,
        monitor_gain: float = 0.85,
    ):
        self.mic_device = mic_device
        self.monitor_device = monitor_device
        self.voice = voice
        self.rate = rate
        self.mic_gain = mic_gain
        self.monitor_gain = monitor_gain
        self._stop_event = threading.Event()
        self._active_threads: List[threading.Thread] = []
        self._lock = threading.Lock()

    def stop(self) -> None:
        """一键秒掐断当前正在播报的语音（主通道+监听通道同步停止）。"""
        self._stop_event.set()

    def _play_on_device(
        self,
        pcm: np.ndarray,
        samplerate: int,
        device_idx: Optional[int],
        gain: float,
    ) -> None:
        import sounddevice as sd

        audio = np.clip(pcm * gain, -1.0, 1.0).astype(np.float32)
        if audio.ndim == 1:
            audio = audio[:, None]

        # 适配设备声道数（部分虚拟声卡要求 2 声道立体声）
        dev_info = sd.query_devices(device_idx, "output")
        max_ch = int(dev_info["max_output_channels"])
        if audio.shape[1] == 1 and max_ch >= 2:
            audio = np.repeat(audio, 2, axis=1)

        block_size = 2048
        pos = 0
        total = len(audio)
        try:
            with sd.OutputStream(
                samplerate=samplerate,
                device=device_idx,
                channels=audio.shape[1],
                dtype="float32",
            ) as stream:
                while pos < total and not self._stop_event.is_set():
                    chunk = audio[pos : pos + block_size]
                    stream.write(chunk)
                    pos += block_size
        except Exception as exc:
            print(f"[TTS 播放警告 device={device_idx}] {exc}")

    @staticmethod
    def _split_clauses(text: str) -> List[str]:
        parts = [p.strip() for p in re.split(r"(?<=[。；！？])", text) if p.strip()]
        return parts if parts else [text]

    def _play_segments_sequence(
        self,
        futures,
        targets: List[Tuple[Optional[int], float]],
    ) -> None:
        import soundfile as sf

        for fut in futures:
            if self._stop_event.is_set():
                break
            try:
                mp3_bytes = fut.result(timeout=15)
                if self._stop_event.is_set():
                    break
                pcm, sr = sf.read(io.BytesIO(mp3_bytes), dtype="float32")
                sub_threads = []
                for dev_idx, gain in targets:
                    th = threading.Thread(
                        target=self._play_on_device,
                        args=(pcm, sr, dev_idx, gain),
                        daemon=True,
                    )
                    th.start()
                    sub_threads.append(th)
                for th in sub_threads:
                    th.join()
            except Exception as exc:
                print(f"[TTS 分句播报警告] {exc}")

    def speak_async(self, text: str) -> float:
        """
        分句并行合成 + 首句即播（大幅压低首字出声延迟），双路同步输出至游戏房间麦与本地耳机。
        返回首句合成出声耗时（秒）。
        """
        self.stop()
        with self._lock:
            for th in self._active_threads:
                th.join(timeout=0.3)
            self._active_threads.clear()
            self._stop_event.clear()

        clauses = self._split_clauses(text)
        t0 = time.perf_counter()
        pool = ThreadPoolExecutor(max_workers=min(3, len(clauses)))
        futures = [
            pool.submit(asyncio.run, synthesize_mp3_bytes(c, self.voice, self.rate))
            for c in clauses
        ]
        # 只等待第一短句合成完即立刻开播，后续短句在后台并行完成
        futures[0].result(timeout=15)
        first_chunk_elapsed = time.perf_counter() - t0

        targets: List[Tuple[Optional[int], float]] = []
        if self.mic_device is not None:
            targets.append((self.mic_device, self.mic_gain))
            if self.monitor_device is not None and self.monitor_device != self.mic_device:
                targets.append((self.monitor_device, self.monitor_gain))
            elif self.monitor_device is None:
                targets.append((None, self.monitor_gain))
        else:
            targets.append((self.monitor_device, self.monitor_gain))

        player = threading.Thread(
            target=self._play_segments_sequence,
            args=(futures, targets),
            daemon=True,
        )
        player.start()
        with self._lock:
            self._active_threads.append(player)
        pool.shutdown(wait=False)
        return first_chunk_elapsed

    def wait_done(self) -> None:
        for th in list(self._active_threads):
            th.join()


def speak_text(
    text: str,
    device_index: Optional[int] = None,
    monitor_device: Optional[int] = None,
    voice: str = "zh-CN-YunxiNeural",
    rate: str = "+14%",
) -> float:
    """便捷同步播报函数（向后兼容 demo_haven_sim.py --speak）。"""
    speaker = DualChannelSpeaker(
        mic_device=device_index,
        monitor_device=monitor_device,
        voice=voice,
        rate=rate,
    )
    elapsed = speaker.speak_async(text)
    speaker.wait_done()
    return elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description="游戏房间麦双路语音播报测试")
    parser.add_argument("--list-devices", action="store_true", help="列出本机音频输出设备")
    parser.add_argument("--device", type=int, default=None, help="主通道虚拟麦设备编号（如 CABLE Input）")
    parser.add_argument("--monitor", type=int, default=None, help="本地耳机监听设备编号（默认系统主耳机）")
    parser.add_argument("--text", type=str, default="", help="要播报的测试指令")
    args = parser.parse_args()

    if args.list_devices:
        list_audio_devices()
        auto_id = find_virtual_cable_device()
        print(f"\n自动检测虚拟声卡结果: {auto_id if auto_id is not None else '未检测到 VB-Cable / VoiceMeeter（请先安装）'}")
        return
    if args.text:
        elapsed = speak_text(args.text, device_index=args.device, monitor_device=args.monitor)
        print(f"TTS 合成耗时: {elapsed:.2f}s")


if __name__ == "__main__":
    main()
