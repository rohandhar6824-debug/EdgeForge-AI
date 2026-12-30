"""Linux-only offline launcher. Deny creation and connection of sockets in this process and children."""

import ctypes as c
import errno
import os
import socket
import sys

lib = c.CDLL("libseccomp.so.2")
lib.seccomp_init.restype = c.c_void_p
ctx = c.c_void_p(lib.seccomp_init(0x7FFF0000))
if not ctx:
    raise RuntimeError("seccomp unavailable")
for name in (b"socket", b"connect"):
    nr = lib.seccomp_syscall_resolve_name(name)
    if nr < 0 or lib.seccomp_rule_add(ctx, 0x50000 | errno.EPERM, nr, 0):
        raise RuntimeError("cannot configure offline mode")
if lib.seccomp_load(ctx):
    raise RuntimeError("cannot enable offline mode")
try:
    socket.socket()
except PermissionError:
    os.execv(sys.executable, [sys.executable, *sys.argv[1:]])
raise RuntimeError("offline verification failed")
