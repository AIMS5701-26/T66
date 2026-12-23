# SPDX-License-Identifier: MIT AND LicenseRef-MITNC-1.0 AND LicenseRef-Team66-Reservation
# Copyright (c) 2026 CUHK AIMS5701 Team66 (2026-Term1)
"""Compare native and expanded BFCL Live Multiple pools with the shared plotter."""
from utils.accuracy_plot import main_combined, main_efficiency


if __name__ == '__main__':
    # Plot Exp5's latest complete run with BFCL-specific title and pool label.
    main_combined(5, 'BFCL Live Multiple', 'native', 'Original Function Sets')
    main_efficiency(5, 'BFCL Live Multiple', 'native', 'Original Function Sets')
