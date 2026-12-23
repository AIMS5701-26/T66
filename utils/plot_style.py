# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""Shared plot colors and numeric parsing for result charts."""
import math


COLORS = ('#1e3a8a', '#93c5fd', '#1e3a8a', '#93c5fd')


def number(row, field):
    """Read a finite nonnegative number, or None for missing data."""
    value = row.get(field, '')
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def reciprocal_scale(values):
    """Return monotone transforms y/(y+c), with c as the smallest positive value."""
    import numpy as np

    positive = [float(v) for v in values if v is not None and float(v) > 0]
    c = min(positive) if positive else 1.0

    def forward(y):
        y = np.asarray(y, dtype=float)
        return y / (y + c)

    def inverse(z):
        z = np.clip(np.asarray(z, dtype=float), 0.0, 1.0 - 1e-9)
        return c * z / (1.0 - z)

    return forward, inverse, c
