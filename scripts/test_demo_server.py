"""Exercise the microphone WebSocket protocol using a WAV, without a browser."""
import argparse
import asyncio
import json
from pathlib import Path
import time

import aiohttp
import numpy as np
import sphn


async def run(args):
    audio, _ = sphn.read(args.audio, sample_rate=24000)
    audio = audio[args.channel] if audio.ndim == 2 else audio
    audio = audio[:round(args.seconds * 24000)]
    frames = len(audio) // 1920
    if frames < 2:
        raise ValueError('at least two frames required')
    chunks, text = [], []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:
        async with session.ws_connect(args.url) as ws:
            ready = await ws.receive_json()
            assert ready['type'] == 'ready', ready
            start = time.perf_counter()
            # One-frame delayed acoustic startup, then one response per frame.
            for i in range(frames):
                await ws.send_bytes(np.asarray(audio[i*1920:(i+1)*1920], dtype='<f4').tobytes())
                if i == 0:
                    continue
                while True:
                    message = await ws.receive()
                    if message.type == aiohttp.WSMsgType.BINARY:
                        wave = np.frombuffer(message.data, dtype='<f4')
                        assert wave.size == 1920 and np.isfinite(wave).all()
                        chunks.append(wave.copy())
                        break
                    if message.type == aiohttp.WSMsgType.TEXT:
                        item = json.loads(message.data)
                        if item['type'] == 'error':
                            raise RuntimeError(item['text'])
                        if item['type'] == 'text':
                            text[:] = [item['text']]
                    else:
                        raise RuntimeError(f'Unexpected message: {message}')
            elapsed = time.perf_counter() - start
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sphn.write_wav(output, np.concatenate(chunks)[None], 24000)
    print(json.dumps({'checkpoint_step': ready['checkpoint_step'], 'frames': len(chunks),
                      'seconds': len(chunks)*.08, 'wall_seconds': elapsed,
                      'real_time_factor': elapsed/(len(chunks)*.08),
                      'text': ''.join(text), 'output': str(output)}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:8998/ws')
    parser.add_argument('--audio', required=True)
    parser.add_argument('--channel', type=int, default=1)
    parser.add_argument('--seconds', type=float, default=6)
    parser.add_argument('--output', default='outputs/checkpoint_60000_demo/websocket.wav')
    asyncio.run(run(parser.parse_args()))
