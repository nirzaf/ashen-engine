"""What processes say to one another, and what they keep for one another. A word is laid out in a piece of memory both see, its
arrays as they are, so whoever reads it copies nothing. That piece has no name and is never left behind. Through the socket goes
only the file, which always fits, so nobody ever waits to be heard."""
import ctypes as ct
from functools import cache
import io
import mmap
import os
import pickle
import socket
import struct
import tempfile
import weakref

HEAD = struct.Struct("<QQ40s")               # where the words begin, where they end, and which piece this is if it has to say so
names = {}                                   # id of a thing that other processes can look up: how to get it there
fallback = None                              # a sandbox may allow temporary files but deny shared memory


class Pickler(pickle.Pickler):
    def reducer_override(self, thing):
        return names.get(id(thing), NotImplemented)


def whole(file):
    """Written a megabyte at a time. Between two writes another thread has its turn, and there may be thousands of arrays."""
    return open(file, "wb", 1 << 20)


def words(thing):
    """What a thing is made of: its arrays, and the rest as bytes."""
    raws, out = [], io.BytesIO()
    Pickler(out, 5, buffer_callback=lambda b: raws.append(b.raw())).dump(thing)
    return raws, out.getvalue()


def lay(raws, rest, room, mark=b""):
    """Where everything goes, and how to put it into the file or memory that room(size) gives."""
    spots, end = [], 64
    for raw in raws:
        spots.append((end, end+raw.nbytes))
        end += -(-raw.nbytes//64)*64
    head = pickle.dumps(spots)
    size = end+8+len(head)+len(rest)
    with room(size) as out:
        for part in (HEAD.pack(end, size, mark), *raws, len(head).to_bytes(8)+head+rest):
            out.write(part)
            out.write(bytes(-memoryview(part).nbytes%64))


@cache
def _mapping_calls():
    """Bind these once per process. Each received file still gets its own mapping."""
    call = ct.CDLL(None, use_errno=True)
    call.mmap.argtypes = ct.c_void_p, ct.c_size_t, ct.c_int, ct.c_int, ct.c_int, ct.c_int64
    call.mmap.restype, call.munmap.argtypes = ct.c_void_p, (ct.c_void_p, ct.c_size_t)
    return call


def seen(file, change=False):
    """The bytes of a file as memory. Python's own mmap first makes a Mac write the file out to its disk, which takes longer than all the rest."""
    size, call = os.fstat(file).st_size, _mapping_calls()
    at = call.mmap(None, size, mmap.PROT_READ | (mmap.PROT_WRITE if change else 0), mmap.MAP_SHARED, file, 0)
    if at == ct.c_void_p(-1).value: raise OSError(ct.get_errno(), "A file cannot be seen as memory")
    page = (ct.c_ubyte*size).from_address(at)
    weakref.finalize(page, call.munmap, at, size).atexit = False                 # when the last array in it goes
    page = memoryview(page).cast("B")
    return page if change else page.toreadonly()


def read(file, change=False, mark=b""):
    """What was laid into a file. Its arrays stay there, and the system fetches or drops them as it likes. A file with
    another mark, or one that is not all there, is not read."""
    page = seen(file, change)
    end, size, said = HEAD.unpack(page[:HEAD.size])
    rest = end+8+int.from_bytes(page[end:end+8])
    if said != mark.ljust(40, b"\0") or not HEAD.size < end < rest < size <= len(page): raise ValueError("This is not the piece it should be")
    spots = pickle.loads(page[end+8:rest])
    if spots and spots[-1][1] > end: raise ValueError("Its parts are not all there")
    return pickle.loads(page[rest:size], buffers=[page[a:b] for a, b in spots])


def pack(*what, folder=None):
    """A file without a name that holds this. In a folder it may be large: when memory gets scarce the system can drop it."""
    global fallback
    folder = folder or fallback
    if folder:
        file, name = tempfile.mkstemp(dir=folder)
        os.unlink(name)
    elif hasattr(os, "memfd_create"):
        file = os.memfd_create("ashen")
    else:
        import _posixshmem
        name = "/ashen-"+os.urandom(8).hex()
        try:
            file = _posixshmem.shm_open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        except PermissionError:
            fallback = tempfile.gettempdir()
            return pack(*what, folder=fallback)
        _posixshmem.shm_unlink(name)

    def room(size):
        if folder: return whole(os.dup(file))
        size += -size%64
        os.ftruncate(file, size)
        return mmap.mmap(file, size, trackfd=False)
    try:
        lay(*words(what), room)
    except BaseException:
        os.close(file)
        raise
    return file


def say(to, *what):
    file = pack(*what)
    try:
        socket.send_fds(to, [b"."], [file])
    finally:
        os.close(file)


def hear(of, change=True):
    _, files, _, _ = socket.recv_fds(of, 1, 1)
    if not files: raise EOFError
    try:
        return read(files[0], change)
    finally:
        os.close(files[0])
