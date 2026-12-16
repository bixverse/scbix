"""Keep private-module aliases out of the published ``objects.inv``."""

import re
import zlib
from pathlib import Path

from mkdocs.plugins import event_priority


# mkdocstrings always registers the canonical path of a re-exported object
# (``scbix.tl._doublets.scdblfinder``) next to its public one, with no option to
# turn that off. Run after the plugin has written the inventory.
@event_priority(-100)
def on_post_build(config, **kwargs):
    path = Path(config.site_dir) / "objects.inv"
    *header, body = path.read_bytes().split(b"\n", 4)
    entries = zlib.decompress(body).decode().splitlines()
    kept = [e for e in entries if not re.match(r"scbix\.\S*\._", e)]
    path.write_bytes(
        b"\n".join(header) + b"\n" + zlib.compress("\n".join(kept).encode() + b"\n")
    )
