"""Finished files only: a movie or sound appears under its name when it is whole."""
import os
from pathlib import Path
import shutil
import tempfile

from studio.schema import Problem


class FinishTimeout(RuntimeError):
    pass


def failed(status, reason):
    if status == 2: raise FinishTimeout("Timed out finishing the movie after 15 minutes.")
    raise RuntimeError(reason.value.decode(errors="replace"))


def publish(dest, write, kinds=(".mp4",".mov")):
    """Give `write` a hidden path beside `dest`, then show the result. Never replaces a file."""
    dest = Path(dest)
    if dest.suffix.lower() not in kinds:
        raise Problem("file", f"End the new file's name in {' or '.join(kinds)}")
    if os.path.lexists(dest):
        raise Problem("file", f"{dest.name} is already there. Choose a new name")
    staging = Path(tempfile.mkdtemp(prefix=".media-", dir=dest.parent))/dest.name
    try:
        write(staging)
        os.link(staging, dest)
    except FinishTimeout:
        staging = None                          # the writer removes both when cancellation finishes
        raise
    finally:
        if staging: shutil.rmtree(staging.parent)


def shrink(found, dest, height, megabytes, encode):
    """Share `megabytes` between picture and sound. Encode again if the first try comes out too big."""
    if not found["width"]:
        raise Problem("file", "Choose a movie with a picture")
    high = min(height, found["height"])//2*2
    wide = round(found["width"]*high/found["height"]/2)*2
    limit = megabytes*1e6
    total = .98*8*limit/found["seconds"]
    audio = int(min(max(.1*total,64000),192000)) if found["sound"] else 0  # Apple's encoder takes no less for stereo.
    # Past this rate the eye gains nothing, however much room there is.
    video = min(total-audio, 8*wide*high*found["fps"]/33)

    def write(staging):
        rate = video
        for _ in range(4):
            if rate<wide*high*found["fps"]/500:  # Too little to show anything but blocks.
                break
            encode(staging, wide, high, int(rate), audio)
            took = staging.stat().st_size
            if took<=limit:
                return
            staging.unlink()
            rate *= .97*limit/took
        raise Problem("megabytes", f"{found['seconds']:.0f} seconds do not fit in {megabytes:g} MB at this size. "
                                   "Choose a lower height or more megabytes")

    publish(dest, write)
