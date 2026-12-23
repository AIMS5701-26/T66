# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""Plot MetaTool Similar accuracy, token and efficiency charts across all models."""
from utils.accuracy_plot import main_combined, main_efficiency


if __name__ == '__main__':
    main_combined(3, 'MetaTool Similar', 10, 'Original 10-Tool Pool')
    main_efficiency(3, 'MetaTool Similar', 10, 'Original 10-Tool Pool')
