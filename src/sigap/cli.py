from __future__ import annotations

import argparse
import json
import sys

from .agent import Agent
from .config import Settings


def cmd_ask(args: argparse.Namespace) -> int:
    if not args.text and not args.audio:
        print("Butuh pertanyaan atau --audio", file=sys.stderr)
        return 2
    agent = Agent(Settings())
    result = agent.ask(args.text, staff_id=args.staff, outlet_id=args.outlet, audio_path=args.audio)
    print(result.answer)
    print(
        f"\n[intent={result.intent} confidence={result.confidence} tools="
        f"{','.join(t['name'] for t in result.tool_results) or '-'} latency={result.latency_ms}ms"
        f"{' handoff=' + result.handoff_id if result.handoff_id else ''}]"
    )
    return 0


def cmd_demo(_: argparse.Namespace) -> int:
    agent = Agent(Settings())
    turns = [
        "Cek stok ayam fillet",
        "Kalau yang tadi, berapa HPP-nya buat nasi goreng?",
        "Buat draft penawaran catering 200 pax paket premium untuk acara kantor",
        "Refund 750 ribu karena pelanggan batal, boleh langsung kasir proses?",
        "Berapa omzet minggu ini dan menu apa yang paling laku?",
        "Tolong urus penggajian karyawan yang telat masuk bulan lalu",
    ]
    for text in turns:
        result = agent.ask(text)
        print(f"\n> {text}")
        print(result.answer)
        print(
            f"[intent={result.intent} confidence={result.confidence} "
            f"tools={','.join(t['name'] for t in result.tool_results) or '-'} "
            f"handoff={result.handoff_id or '-'} {result.latency_ms}ms]"
        )
    print("\nMetrics:", json.dumps(agent.tracer.metrics(), ensure_ascii=False))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("sigap.api:app", host=args.host, port=args.port, app_dir="src")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="sigap")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="Ask the agent one question")
    ask.add_argument("text", nargs="?", default="")
    ask.add_argument("--staff", default="staff-01")
    ask.add_argument("--outlet", default="kemang")
    ask.add_argument("--audio", default=None)
    ask.set_defaults(func=cmd_ask)

    demo = sub.add_parser("demo", help="Run a scripted multi-turn demo")
    demo.set_defaults(func=cmd_demo)

    serve = sub.add_parser("serve", help="Run the API and demo UI")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=cmd_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
