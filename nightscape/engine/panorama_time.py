"""Reference-time rotation for a stationary panorama viewpoint."""
from datetime import datetime, timezone

import numpy as np


J2000 = datetime(2000, 1, 1, 12, tzinfo=timezone.utc)


def capture_local_time(value, offset=None):
    """Parse the recorded local wall time and its offset, when present."""
    if not isinstance(value, str):
        return None
    value = value.strip()
    if value[4:5] == ':':
        value = value.replace(':', '-', 2)
    try:
        instant = datetime.fromisoformat(value.replace('Z', '+00:00'))
        if (instant.tzinfo is None and isinstance(offset, str) and offset.startswith(('+', '-'))
                and value[10:11] in ('T', ' ')):
            instant = datetime.fromisoformat(value + offset)
        return instant
    except (OverflowError, ValueError):
        return None


def capture_timestamp(value, offset=None):
    """Resolve ISO and EXIF capture clocks that explicitly identify their UTC offset."""
    instant = capture_local_time(value, offset)
    if instant is None or instant.tzinfo is None:
        return None
    try:
        return instant.astimezone(timezone.utc)
    except (OverflowError, ValueError):
        return None


def axial_rotation(axis, angle):
    """Active right-handed rotation around a Cartesian axis."""
    a, b = (axis + 1) % 3, (axis + 2) % 3
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.eye(3)
    rotation[a, a] = rotation[b, b] = c
    rotation[b, a], rotation[a, b] = s, -s
    return rotation


def earth_orientation(instant):
    """Mean J2000 catalog vectors to approximate Earth-fixed vectors."""
    days = (instant - J2000).total_seconds() / 86400.
    centuries = days / 36525.
    t = centuries
    # IAU 1982 mean sidereal angle using UTC as an approximation to UT1.
    gmst = (280.46061837 + 360.98564736629*days + t*t*(.000387933 - t/38710000.)) % 360.
    # Lieske/IAU 1976 J2000 precession angles in arcseconds, evaluated as active rotations.
    zeta = t*(2306.2181 + t*(.30188 + .017998*t))
    z = t*(2306.2181 + t*(1.09468 + .018203*t))
    theta = t*(2004.3109 - t*(.42665 + .041833*t))
    precession = (axial_rotation(2, np.deg2rad(z/3600.)) @ axial_rotation(1, -np.deg2rad(theta/3600.)) @
                  axial_rotation(2, np.deg2rad(zeta/3600.)))
    return axial_rotation(2, -np.deg2rad(gmst)) @ precession
