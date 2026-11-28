"""Example 37: homologation strength checks (UN R14, R17, R21, R12).

Synthetic results for one car's front seat and cockpit, shaped like CAE
output (force from rcforc or secforc, paths from nodout, headform
acceleration). Replace them with your own runs, for example
``read_binout(run).output("rcforc")`` and ``.output("nodout")``.

1. R14 seat belt anchorages (09 series): test loads for an M1 car with
   the anchorages on the seat, the pull test, the upper anchorage path.
2. R17 seats (08 series): seat-back moment, head restraint, rear of
   seat headform, luggage displacement.
3. R21 interior fittings (01 series): headform on the trim, projections.
4. R12 steering (04 series): column movement, body block, headform.
5. One sheet for the whole programme.
"""

import numpy as np

from crashmetrics import strength as st
from crashmetrics.homologation import combine

t = np.linspace(0.0, 0.4, 4001)                       # s


def ramp_hold(target, ramp=0.06, hold=0.24, drop_at=None):
    """Force rising to ``target``, held, then released; ``drop_at`` (s)
    makes the anchorage give way early."""
    end = 0.06 + hold if drop_at is None else drop_at
    return np.interp(t, [0.0, ramp, end, end + 0.01, 0.4],
                     [0.0, target, target, 0.0, 0.0])


# --- 1. R14 anchorages -------------------------------------------------------------
loads = st.r14_09_test_loads("M1", "three_point", seat_mass=24.0)
print("R14 09 series test loads, M1, anchorages on the seat:")
for name, force in loads.items():
    print(f"  {name:6s} {force:8.0f} N")

r_point = (2050.0, -360.0, 310.0)                     # mm, x rearward
upper_path = np.column_stack([np.linspace(2140, 2068, t.size),
                              np.full(t.size, -330.0), np.full(t.size, 905.0)])
forces = {"torso": ramp_hold(13_520.0), "lower": ramp_hold(13_480.0),
          "seat": ramp_hold(loads["seat"] + 50.0)}
r14 = st.check_r14_09(t, forces, loads, upper_anchorage=upper_path,
                      r_point=r_point, forward="-x", plane="r_and_c")
print(r14.summary())
weak = dict(forces, lower=ramp_hold(13_480.0, drop_at=0.21))   # a weld lets go
print(st.check_r14_09(t, weak, loads).summary())
print()

# --- 2. R17 seats ------------------------------------------------------------------
m = 600.0 * t / 0.4
print(st.check_r17_08_seat_back(t, m, broke=False).summary())
hr = st.check_r17_08_head_restraint(t, 450.0 * t / 0.4, 118.0 * t / 0.4,
                                    force=1100.0 * t / 0.4, head_restraint_broke=False)
print(hr.summary())
th = np.linspace(0.0, 0.05, 5001)
seat_rear = np.where((th > 0.004) & (th < 0.014), 86.0 * np.sin(np.pi * (th - 0.004)
                                                                  / 0.010), 0.0)
print(st.check_r17_08_energy_dissipation(th, seat_rear).summary())
n = 200
head_restraint = np.column_stack([np.linspace(2010, 1915, n), np.zeros(n),
                                  np.full(n, 1080.0)])
seat_back = np.column_stack([np.linspace(1990, 1941, n), np.zeros(n),
                             np.full(n, 860.0)])
luggage = st.check_r17_08_luggage(r_point, "-x", head_restraint=head_restraint,
                                  seat_back=seat_back, locks_held=True)
print(luggage.summary())
print()

# --- 3. R21 interior fittings ------------------------------------------------------
trim = np.where((th > 0.003) & (th < 0.015), 82.0 * np.sin(np.pi * (th - 0.003)
                                                            / 0.012), 0.0)
print(st.check_r21_01_energy_dissipation(th, trim, speed_kmh=24.1).summary())
print(st.check_r21_01_projection({"hazard switch": 8.5, "mirror knob": 11.0,
                                  "coat hook": 16.0},
                                 detached={"coat hook": True}).summary())
print()

# --- 4. R12 steering ---------------------------------------------------------------
column_x = np.concatenate([np.linspace(0, 88, 60), np.linspace(88, 81, 40)])
column_z = np.concatenate([np.linspace(0, 34, 60), np.linspace(34, 30, 40)])
print(st.check_r12_04_frontal(rearward=column_x, upward=column_z,
                              speed_kmh=48.6).summary())
tb = np.linspace(0.0, 0.12, 12001)
block = np.interp(tb, [0, 0.02, 0.045, 0.07, 0.12], [0, 6200, 10_350, 0, 0])
print(st.check_r12_04_body_block(tb, block, speed_kmh=24.2).summary())
wheel = np.where((th > 0.004) & (th < 0.016), 92.0 * np.sin(np.pi * (th - 0.004)
                                                             / 0.012), 0.0)
print(st.check_r12_04_headform(th, wheel, cfc=None).summary())
print()

# --- 5. One sheet ----------------------------------------------------------------
sheet = combine(
    "Programme X front seat and cockpit", r14, hr, luggage,
    st.check_r12_04_body_block(tb, block),
    st.check_r12_04_headform(th, wheel, cfc=None),
)
print(f"{sheet.regulation}: {'PASS' if sheet.passed else 'FAIL'}, "
      f"{len(sheet.requirements)} requirements, worst {sheet.worst}")
print("failures:", ", ".join(sheet.failures) or "none")
