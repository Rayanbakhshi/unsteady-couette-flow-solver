"""Unsteady Couette flow solved with implicit and Crank-Nicolson schemes."""

import math

import matplotlib.pyplot as plt
import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, Side


nu = 1.0
H = 1.0
alpha = 0.5
total_time = 0.1


def get_inputs():
    """Read and validate dt, dz, and the method."""
    while True:
        try:
            dt = float(input("Enter dt (s): "))
            if not math.isfinite(dt) or dt <= 0.0:
                raise ValueError
        except ValueError:
            print("Invalid input. dt must be a positive number.")
            continue

        if not np.isclose(0.1 / dt, round(0.1 / dt), rtol=0.0, atol=1e-9):
            print("Invalid input. 0.1/dt must be an integer.")
            continue
        break

    while True:
        try:
            dz = float(input("Enter dz (cm): "))
            if not math.isfinite(dz) or dz <= 0.0:
                raise ValueError
        except ValueError:
            print("Invalid input. dz must be a positive number.")
            continue

        if not np.isclose(1.0 / dz, round(1.0 / dz), rtol=0.0, atol=1e-9):
            print("Invalid input. 1/dz must be an integer.")
            continue
        break

    while True:
        try:
            method_choice = int(input("Enter Method (1 = Implicit, 2 = Semi-implicit (Crank-Nicolson)): "))
            if method_choice not in (1, 2):
                raise ValueError
        except ValueError:
            print("Invalid input. Method must be 1 or 2.")
            continue
        break

    method_name = "Implicit" if method_choice == 1 else "Semi-Implicit (Crank-Nicolson)"
    return dt, dz, method_choice, method_name


def thomas(A, B, C, D):
    """Solve a tridiagonal system using the given P/Q forward-backward formulas."""
    n = len(D) - 2
    P = np.zeros(n + 1, dtype=float)
    Q = np.zeros(n + 1, dtype=float)

    # Forward loop: i = 1 through n.
    for i in range(1, n + 1):
        denominator = B[i] - A[i] * P[i - 1]
        P[i] = C[i] / denominator
        Q[i] = (D[i] - A[i] * Q[i - 1]) / denominator

    # Backward loop: x_n = Q_n, then x_i = Q_i - P_i*x_{i+1}.
    x = np.zeros(n + 1, dtype=float)
    x[n] = Q[n]
    for i in range(n - 1, 0, -1):
        x[i] = Q[i] - P[i] * x[i + 1]
    return x


def build_coefficients(u, u_top_n, u_top_n_plus_1, dt, dz, r, N, method_choice):
    """Build A, B, C, and D arrays for all interior nodes."""
    n = N - 1
    A = np.zeros(N + 1, dtype=float)
    B = np.zeros(N + 1, dtype=float)
    C = np.zeros(N + 1, dtype=float)
    D = np.zeros(N + 1, dtype=float)

    for i in range(1, N):
        if method_choice == 1:
            A[i] = r
            B[i] = -(1.0 + 2.0 * r)
            C[i] = r
            D[i] = -u[i]

            if i == N - 1:
                C[i] = 0.0
                D[i] = D[i] - r * u_top_n_plus_1
        else:
            A[i] = r / 2.0
            B[i] = -(1.0 + r)
            C[i] = r / 2.0
            explicit_part = (
                (1.0 - r) * u[i]
                + (r / 2.0) * (u[i + 1] + u[i - 1])
            )
            D[i] = -explicit_part

            if i == N - 1:
                C[i] = 0.0
                D[i] = D[i] - (r / 2.0) * u_top_n_plus_1

        if i == 1:
            A[i] = 0.0

    return A, B, C, D


def solve(dt, dz, r, method_choice, method_name):
    """Set the grid and time-march the complete velocity field."""
    N = int(round(1.0 / dz))
    nsteps = int(round(0.1 / dt))
    z = np.linspace(0.0, H, N + 1)
    t = np.linspace(0.0, total_time, nsteps + 1)

    u = np.zeros((N + 1, nsteps + 1), dtype=float)
    u[N, :] = 100.0 * t
    u[0, :] = 0.0

    for k in range(1, nsteps + 1):
        u_top_n = u[N, k - 1]
        u_top_n_plus_1 = u[N, k]
        A, B, C, D = build_coefficients(
            u[:, k - 1],
            u_top_n,
            u_top_n_plus_1,
            dt,
            dz,
            r,
            N,
            method_choice,
        )
        x = thomas(A, B, C, D)
        u[1:N, k] = x[1:N]
        u[0, k] = 0.0
        u[N, k] = u_top_n_plus_1

    return z, t, u


def print_table(z, t, u, method_name, dt, dz, r):
    """Print the result table with top-to-bottom rows."""
    print(
        f"Method: {method_name} | dt = {dt:g} s | dz = {dz:g} cm | r = {r:.6g}"
    )

    headers = [f"t={time:g}" for time in t]
    print(f"{'i':>3} | {'z':>6} | " + " | ".join(f"{header:>10}" for header in headers))
    print("-" * (13 + 13 * len(headers)))

    N = len(z) - 1
    for i in range(N, -1, -1):
        node_label = "-" if i == 0 or i == N else str(i)
        row = " | ".join(f"{u[i, k]:10.6f}" for k in range(len(t)))
        print(f"{node_label:>3} | {z[i]:6.4f} | {row}")


def save_to_excel(z, t, u, method_name, sheet_name, dt, dz, r):
    """Create or update only the sheet for the selected method."""
    import os

    filename = "CFD.xlsx"
    if os.path.exists(filename):
        workbook = load_workbook(filename)
    else:
        workbook = Workbook()
        workbook.remove(workbook.active)

    if sheet_name in workbook.sheetnames:
        workbook.remove(workbook[sheet_name])
    worksheet = workbook.create_sheet(sheet_name)

    worksheet["A1"] = f"Method: {method_name}"
    worksheet["C1"] = f"dt = {dt:g} s"
    worksheet["E1"] = f"dz = {dz:g} cm"
    worksheet["G1"] = f"r = {r:.6g}"

    header_row = 3
    worksheet.cell(header_row, 1, "i")
    worksheet.cell(header_row, 2, "z")
    for k, time in enumerate(t, start=3):
        worksheet.cell(header_row, k, f"t={time:g}")

    N = len(z) - 1
    for row_number, i in enumerate(range(N, -1, -1), start=header_row + 1):
        node_label = "-" if i == 0 or i == N else i
        worksheet.cell(row_number, 1, node_label)
        worksheet.cell(row_number, 2, float(z[i]))
        for k in range(len(t)):
            worksheet.cell(row_number, k + 3, float(u[i, k]))

    worksheet.freeze_panes = "C4"
    worksheet.auto_filter.ref = (
        f"A{header_row}:{worksheet.cell(header_row, len(t) + 2).coordinate}"
    )

    thin = Side(style="thin", color="000000")
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    for row in worksheet.iter_rows(
        min_row=1,
        max_row=N + header_row + 1,
        min_col=1,
        max_col=len(t) + 2,
    ):
        for cell in row:
            cell.alignment = Alignment(horizontal="center", vertical="center")
            if cell.row == header_row:
                cell.font = Font(bold=True)
            if cell.row >= header_row:
                cell.border = border

    worksheet.column_dimensions["A"].width = 8
    worksheet.column_dimensions["B"].width = 10
    for column in range(3, len(t) + 3):
        worksheet.column_dimensions[
            worksheet.cell(header_row, column).column_letter
        ].width = 12

    workbook.save(filename)


def plot_profiles(z, t, u, method_name, dt, dz):
    """Plot velocity time histories for representative interior nodes."""
    plt.figure(figsize=(9, 6))

    N = len(z) - 1
    interior_count = N - 1

    if interior_count <= 10:
        selected_indices = np.arange(1, N)
    else:
        selected_indices = np.unique(
            np.round(np.linspace(1, N - 1, 10)).astype(int)
        )

    selected_count = len(selected_indices)
    colors = plt.get_cmap("viridis")(
        np.linspace(0.0, 1.0, selected_count)
    )

    for position, i in enumerate(selected_indices):
        plt.plot(
            t,
            u[i, :],
            linewidth=2,
            color=colors[position],
            label=f"{z[i]:g}",
        )

    plt.xlabel("t (s)")
    plt.ylabel("u (cm/s)")
    plt.title(
        f"Case: dt = {dt:g} s and dz = {dz:g} cm - {method_name}"
    )
    plt.xlim(0.0, 1.2 * t[-1])
    plt.ylim(
        0.0,
        1.05 * np.max(u[selected_indices, :]),
    )

    plt.grid(
        True,
        which="major",
        axis="both",
        linewidth=0.5,
        alpha=0.7,
    )

    legend_columns = 2 if selected_count > 8 else 1
    plt.legend(
        title="z (cm)",
        loc="center left",
        bbox_to_anchor=(1.02, 0.5),
        ncol=legend_columns,
        fontsize="small",
    )

    plt.tight_layout(rect=(0.0, 0.0, 0.82, 1.0))
    plt.show()


def main():
    dt, dz, method_choice, method_name = get_inputs()
    r = nu * dt / dz**2
    z, t, u = solve(dt, dz, r, method_choice, method_name)

    print_table(z, t, u, method_name, dt, dz, r)
    sheet_name = "Implicit" if method_choice == 1 else "Semi-Implicit (Crank-Nicolson)"
    save_to_excel(z, t, u, method_name, sheet_name, dt, dz, r)
    plot_profiles(z, t, u, method_name, dt, dz)


if __name__ == "__main__":
    main()