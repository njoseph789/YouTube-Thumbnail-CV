"""Read thumbnails from a Google Drive zip or from a folder, without caring which.

A thumbnail is any .jpg whose parent folder is its channel: <channel>/<video_id>.jpg.
That matches the Drive zip ("Thumbnail Images/<channel>/<id>.jpg", or "raw/..." since
the Drive folder was renamed), the scraper's local copy (images/Thumbnail Images/), and
a folder that several unzipped Drive parts were extracted into (searched recursively).
"""
import io
import os
import zipfile

from PIL import Image


class ThumbSource:
    def __init__(self, path):
        self.path = path
        self._zip = None
        self._files = {}  # (channel, video_id) -> path on disk or name inside the zip
        if os.path.isdir(path):
            for dirpath, _, filenames in os.walk(path):
                for f in filenames:
                    if f.lower().endswith(".jpg"):
                        key = (os.path.basename(dirpath), os.path.splitext(f)[0])
                        self._files[key] = os.path.join(dirpath, f)
        else:
            self._zip = zipfile.ZipFile(path)
            for n in self._zip.namelist():
                parts = n.split("/")
                if len(parts) >= 2 and n.lower().endswith(".jpg"):
                    self._files[(parts[-2], os.path.splitext(parts[-1])[0])] = n
        if not self._files:
            raise SystemExit(f"no <channel>/<video_id>.jpg thumbnails found in {path}")

    def keys(self):
        """Sorted (channel, video_id) pairs."""
        return sorted(self._files)

    def read(self, channel, video_id):
        ref = self._files[(channel, video_id)]
        if self._zip is None:
            with open(ref, "rb") as fh:
                return fh.read()
        return self._zip.read(ref)

    def image(self, channel, video_id):
        return Image.open(io.BytesIO(self.read(channel, video_id))).convert("RGB")
