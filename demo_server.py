"""Local microphone demo for this repository's custom checkpoints."""
import argparse
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
from aiohttp import web

from full_duplex.inference import load_runtime
from full_duplex.streaming import StreamingGenerator
from full_duplex.sampling import add_repetition_args, repetition_kwargs
from moshi.utils.compile import no_cuda_graph


def session_settings(query, defaults):
    settings = dict(defaults)
    for key in defaults:
        if key in query:
            value = query[key]
            if key == 'greedy':
                if value not in ('true', 'false'):
                    raise ValueError('greedy must be true or false')
                settings[key] = value == 'true'
            else:
                settings[key] = int(value) if key.endswith('_window') else float(value)
    repetition_kwargs(argparse.Namespace(**settings))
    for key, value in settings.items():
        if key.endswith('_window') and value > 4096:
            raise ValueError('window must be <= 4096')
        if key.endswith('_penalty') and value > 10:
            raise ValueError('penalty must be <= 10')
    return settings


def main():
    parser = argparse.ArgumentParser()
    add_repetition_args(parser)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--model')
    parser.add_argument('--disable-lfm3-triton', action='store_true')
    parser.add_argument('--device', default='cuda', choices=['cpu', 'cuda'])
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8998)
    parser.add_argument('--max-session-seconds', type=float, default=60)
    parser.add_argument('--sample', action='store_true')
    args = parser.parse_args()
    penalties = repetition_kwargs(args)
    defaults = {**penalties, 'greedy': not args.sample}
    args.config = None
    args.trust_remote_code = None
    args.mimi_checkpoint = None
    from moshi.models import loaders
    args.mimi_repo = loaders.DEFAULT_REPO
    args.mimi_device = None
    args.seed = 42
    config, tokenizer, model, mimi, step = load_runtime(args)
    busy = False

    async def index(request):
        return web.FileResponse(Path(__file__).parent / 'demo' / 'index.html')

    async def settings(request):
        return web.json_response(defaults)

    async def socket(request):
        nonlocal busy
        if busy:
            raise web.HTTPServiceUnavailable(text='One session at a time')
        try:
            decoding = session_settings(request.query, defaults)
        except (ValueError, OverflowError) as error:
            raise web.HTTPBadRequest(text=str(error)) from error
        busy = True
        ws = web.WebSocketResponse(max_msg_size=mimi.frame_size * 8, compress=False)
        try:
            await ws.prepare(request)
            generator = StreamingGenerator(model, text_eos_id=tokenizer.eos_token_id, **decoding)
            text_tokens = []
            await ws.send_json({'type': 'ready', 'sample_rate': mimi.sample_rate, 'frame_size': mimi.frame_size, 'checkpoint_step': step, 'decoding': decoding})
            with ExitStack() as stack:
                stack.enter_context(torch.inference_mode())
                stack.enter_context(no_cuda_graph())
                stack.enter_context(mimi.streaming(1))
                async for message in ws:
                    if message.type != web.WSMsgType.BINARY:
                        break
                    if len(message.data) != mimi.frame_size * 4:
                        await ws.close(code=1003, message=b'expected one float32 PCM frame')
                        break
                    pcm = np.frombuffer(message.data, dtype='<f4').copy()
                    if not np.isfinite(pcm).all():
                        await ws.close(code=1003, message=b'nonfinite PCM')
                        break
                    wave = torch.from_numpy(pcm).clamp(-1, 1).view(1, 1, -1).to(model.device)
                    result = generator.step(mimi.encode(wave))
                    if result is not None:
                        token, codes = result
                        output = mimi.decode(codes).float().cpu().numpy().astype('<f4').tobytes()
                        await ws.send_bytes(output)
                        if token not in (config.text_padding_id, config.text_epad_id):
                            text_tokens.append(token)
                            await ws.send_json({'type': 'text', 'text': tokenizer.decode(text_tokens)})
                    if generator.step_index / config.frame_rate >= args.max_session_seconds:
                        await ws.close(message=b'session limit reached; reconnect')
                        break
        except Exception as error:
            import logging
            logging.exception('demo session failed')
            if ws.prepared and not ws.closed:
                await ws.send_json({'type': 'error', 'text': str(error)})
                await ws.close()
        finally:
            busy = False
        return ws

    app = web.Application()
    app.router.add_get('/', index)
    app.router.add_get('/settings', settings)
    app.router.add_get('/ws', socket)
    web.run_app(app, host=args.host, port=args.port)


if __name__ == '__main__':
    main()
