"""Read a leading total duration and put free pose rows on that clock."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import replace
from decimal import ROUND_HALF_UP, Decimal

from .kinematics import FPS
from .tempo import instants, map_clock, support_clock

# Match a complete leading clause. Time markers such as "after 3s" and
# "0.3秒时" name events and must never change the duration.
_HEADER = re.compile(
    r"""(?:
    (?:(?:动作)?(?:全程|全长|总长|时长|用时|总时长|共计|共)\s*(?:为|是|:)?\s*)?
       (?:大?约\s*)?
       (?P<zh>[0-9]{1,6}(?:\.[0-9]{1,9})?)\s*秒
    |
    (?:(?:total\s+(?:length|duration)|duration|length)\s*(?:is|:)?\s*)?
       (?:(?:about|roughly|approximately)\s+)?
       (?P<en>[0-9]{1,6}(?:\.[0-9]{1,9})?)\s*(?:seconds?|secs?|s)
    )
    \s*(?=$|[,;。!、:]|\.(?=\s|$)|\n)""",
    re.IGNORECASE | re.VERBOSE,
)


def header_frames(caption: str):
    """Return a total frame count, or None if there is no duration header.

    Seconds describe playback length, including the first frame. Decimal
    ties round up. Duration headers must be a separate first clause.
    """
    if not isinstance(caption, str):
        raise TypeError("Expected a caption")
    s = unicodedata.normalize("NFKC", caption).strip()
    match = _HEADER.match(s)
    if not match:
        return None
    seconds = Decimal(match["zh"] or match["en"])
    n = int((seconds * int(FPS)).to_integral_value(rounding=ROUND_HALF_UP))
    if n < 1:
        raise ValueError("The total duration must cover at least one frame")
    return n


def set_duration(program, frames):
    """Uniformly retime keys while carrying palm support. Do not merge beats."""
    if type(frames) is not int or frames < 1:
        raise ValueError("Expected a positive integer number of frames")
    if frames == program.frames:
        return program
    if any(b.get("palm_support") not in ("plant", "slide") for b in program.bindings):
        raise ValueError("Edit scene and motion clocks together")
    bare = replace(program, bindings=[])
    ticks = instants(bare)
    if len(ticks) < 2 or ticks[0] != 0 or ticks[-1] != program.frames - 1:
        raise ValueError("Expected two distinct endpoint poses")
    if frames < len(ticks):
        raise ValueError("The total duration leaves fewer frames than distinct poses")
    adjusted = support_clock(program, map_clock(bare, ticks, frames, None))
    if adjusted.frames != frames:
        raise ValueError("The requested duration is too short to preserve palm support")
    return adjusted
