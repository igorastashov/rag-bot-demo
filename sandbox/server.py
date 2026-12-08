"""Offline IPC service. Each calculation runs in a fresh, resource-limited process."""
import json
import os
import resource
import socketserver
import subprocess
import sys

SOCKET = "/ipc/analysis.sock"


def limits():
    for key, value in ((resource.RLIMIT_CPU, 8), (resource.RLIMIT_AS, 768 << 20),
                       (resource.RLIMIT_FSIZE, 2 << 20), (resource.RLIMIT_NOFILE, 64),
                       (resource.RLIMIT_CORE, 0)):
        resource.setrlimit(key, (value, value))


class Request(socketserver.StreamRequestHandler):
    timeout = 5

    def handle(self):
        request = self.rfile.readline(32769)
        if len(request) > 32768 or not request.endswith(b"\n"):
            return
        try:
            job = subprocess.run([sys.executable, "-I", "/opt/analysis/worker.py"], input=request,
                                 capture_output=True, timeout=12, preexec_fn=limits, cwd="/tmp")
            result = json.loads(job.stdout) if job.returncode == 0 else {"error": "Вычисление остановлено"}
        except (ValueError, subprocess.TimeoutExpired):
            result = {"error": "Превышен предел выполнения Python"}
        self.wfile.write(json.dumps(result).encode() + b"\n")


if __name__ == "__main__":
    if os.path.exists(SOCKET):
        os.unlink(SOCKET)
    with socketserver.UnixStreamServer(SOCKET, Request) as server:
        os.chmod(SOCKET, 0o666)
        server.serve_forever()
