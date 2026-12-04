# Created by hanjunyi
"""Build/load this project's native compiler support without external paths."""
import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys


def load_library():
    if not sys.platform.startswith('linux'):
        raise RuntimeError('This compiler support build currently targets Linux')
    sources = Path(__file__).resolve().parent
    build = sources.parents[1] / 'build'
    build.mkdir(exist_ok=True)
    library = build / 'dlavm_support.so'
    stamp = build / 'dlavm_support.sha256'
    command = shlex.split(os.environ.get('CXX', 'g++'))
    signature = hashlib.sha256()
    for name in ('process.cc', 'process.h'):
        signature.update((sources / name).read_bytes())
    signature.update((platform.machine() + repr(command)).encode())
    digest = signature.hexdigest()
    with (build / 'dlavm_support.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.exists() or not stamp.exists() or stamp.read_text() != digest:
            temporary = build / f'dlavm_support.{os.getpid()}.so'
            try:
                subprocess.run(command + ['-O2', '-fno-strict-aliasing', '-shared', '-fPIC',
                                          str(sources / 'process.cc'), '-o', str(temporary)], check=True)
                temporary.replace(library)
                stamp.write_text(digest)
            finally:
                if temporary.exists():
                    temporary.unlink()
    return ctypes.CDLL(str(library), ctypes.RTLD_GLOBAL)
