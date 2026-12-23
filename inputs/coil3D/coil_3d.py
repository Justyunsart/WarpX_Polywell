""" 
Requires WarpX 26.11 for Te and Pe diagnostics

NOTE: Important, to be included in paper if these runs are used.

Kinetic maintains its distribution throughout a no-coil run, capturing a density ratio measured:injected of 1.0

Thermal and Equal begin to be more ram-dominated than our reference parameters claim them to be, 
with Thermal having a large weight towards higher ram-pressure.

Note that a plasma will quickly expand into open space, a hot one more so than a cold one.

As a result, density gradients become large for the thermal regime. These end up producing a large
potential where this gradient is high, right near the injection plane. Te scales this potential, which
is why it goes to zero at Te = 0. 

Only inward-moving ions are injected, which also makes hot beams sparser and faster, even at Te = 0.

Raising Ti strengthens the one-way injection effect: ions arrive sparser and faster, so the beam 
is less thermal than its reference.

It may be best to label these as "cold", "warm" and "hot" beams.

Hypothesis: "at the same reference pressure, does a hotter stream leak more or less than a cold one?"

We inject three hydrogen beams with equal reference pressure (β = 1) but different partition between 
directed and thermal energy. We characterise each as it arrives at the coil, and compare how the 
cusp responds.

In order to decrease impact of near-wire (no longer infinitely thin), a smoothing
factor is used, dx/2 for the expressions. This allows for smaller substepping as well.

This is a blurred wire rather than a solid one with a hard edge, wire_eps is a 
"softening length".
"""

import numpy as np
import scipy.constants as sc
from pywarpx import picmi, warpx
from dataclasses import dataclass, field
import warpx_polywell.bext.aext as aext
import warpx_polywell.bext.analytic as analytic
from warpx_polywell.utils.config_coil3d import save_cfg_to_json

from scipy.special import erf

import sys

C    = sc.c
E_C  = sc.e
M_P  = sc.m_p
M_E  = sc.m_e
EV   = sc.eV
MU0  = 4 * np.pi * 1e-7
EPS0 = sc.epsilon_0
# NOTE: Benchmarking
MAX_STEPS = 100
TOTAL_TIME = 20e-6
NUM_DIAGS = 100

def get_Ti_Te_for_kinetic(Pb, beta_tot, scale, n):
    Ti_Te = Pb * beta_tot / ((scale + 1) * n * sc.eV)
    return Ti_Te

def get_vd_for_thermal(Pb, beta_tot, scale, n):
    vd = np.sqrt(Pb * beta_tot / ((scale + 1) * sc.m_p * n))
    return vd 

def get_vd_from_pth(pth, scale, n):
    vd = np.sqrt(scale * pth / (sc.m_p * n))
    return vd 

def get_Ti_Te_from_pk(pk, scale, n):
    Ti_Te = scale * pk / (n * sc.eV)
    return Ti_Te 

def get_pk(n, vd):
    return n * sc.m_p * vd**2 

def get_pth(n, Ti_Te):
    return n * sc.eV * Ti_Te

def get_pb(B):
    return B**2 / 2 / sc.mu_0

def print_params(params):
    print(f"[vd] {params['v_drift']:.3e} m/s")
    print(f"[Ti_Te] {params['Ti_Te']:.3e} eV")
    print(f"[bk] {params['beta_k']:.3f}")
    print(f"[bth] {params['beta_th']:.3f}")
    print(f"[ratio bk / bth] {params['beta_k'] / params['beta_th']:.3f}")
    print(f"[b_tot] {params['beta_k'] + params['beta_th']:.3f}")

def get_thermal_run_params(ratio, n, beta_tot, Pb):
    vd = get_vd_for_thermal(Pb, beta_tot, ratio, n)
    pk = get_pk(n, vd)
    Ti_Te = get_Ti_Te_from_pk(pk, ratio, n)
    pth = get_pth(n, Ti_Te)
    bk = pk / Pb
    bth = pth / Pb

    params = {
        "v_drift": vd,
        "Ti_Te": Ti_Te,
        "pk": pk, 
        "pth": pth,
        "beta_k": bk,
        "beta_th": bth,
        "beta_tot": bk + bth
    }

    return params

def get_kinetic_run_params(ratio, n, beta_tot, Pb):
    Ti_Te = get_Ti_Te_for_kinetic(Pb, beta_tot, ratio, n)
    pth = get_pth(n, Ti_Te)
    vd = get_vd_from_pth(pth, ratio, n)
    pk = get_pk(n, vd)
    bk = pk / Pb
    bth = pth / Pb

    params = {
            "v_drift": vd,
            "Ti_Te": Ti_Te,
            "pk": pk, 
            "pth": pth,
            "beta_k": bk,
            "beta_th": bth,
            "beta_tot": bk + bth
    }

    return params

def get_run_params(run_type: str, ratio, n, beta_tot, Pb):
    """
    run_type:
        "thermal" | "kinetic" | "equal"

        Denotes where ratio weighting is applied. Thermal applies weight to thermal pressure such that it is the dominant pressure by said ratio, and so on. 

    ratio:
        How to weight the dominant pressure

    n: 
        Input plasma density

    beta_tot:
        Desired total beta, beta_k + beta_th

    Pb:
        Magnetic field pressure/energy
    """
    if run_type == "thermal":
        run_params = get_thermal_run_params(ratio, n, beta_tot, Pb)
    elif run_type == "kinetic":
        run_params = get_kinetic_run_params(ratio, n, beta_tot, Pb)
    elif run_type == "equal":
        run_params = get_thermal_run_params(1.0, n, beta_tot, Pb)
    else:
        raise Exception('Unknown runtype provided. One of "thermal" | "kinetic" | "equal".')
    return run_params

### MPI SAFE IF WE DECIDE TO DO SO
try:
    from mpi4py import MPI
    _comm = MPI.COMM_WORLD
    _rank = _comm.Get_rank()
    _size = _comm.Get_size()
except ImportError:
    _comm = None
    _rank = 0
    _size = 1

def confirm_or_exit(prompt: str) -> None:
    proceed = True
    if _rank == 0 and sys.stdin.isatty():
        answer = input(prompt).strip().lower()
        while answer not in ("y", "n"):
            answer = input(prompt).strip().lower()
        proceed = (answer == "y")

    if _comm is not None and _size > 1:
        proceed = _comm.bcast(proceed, root=0)

    if not proceed:
        sys.exit(0)

def whistler_dt(n_floor, dx, B_max, safety=0.9, q=sc.e):
    """Largest field substep [s] that resolves the fastest grid whistler at the worst corner
    (peak |B|, density floor), following the WarpX hybrid authors' CFL with k = 1/dx:
        omega_w = B / (mu0 n q dx^2)  ->  dt_field = safety / omega_w."""
    return safety * sc.mu_0 * n_floor * q * dx**2 / B_max


def substeps(dt, dt_field):
    """Number of field substeps per outer step: enough that dt / substeps <= dt_field,
    rounded up to EVEN (WarpX RK4 splits the substeps over two half-steps)."""
    s = int(np.ceil(dt / dt_field))
    return s + (s % 2)

@dataclass
class SingleCoil3DConfig:

    # Stream params
    n_stream:   float = 1e18    # m^-3
    beta_tot:   float = 1.0     # total bk + bth beta value
    ratio:      float = 10.0    # ratio of bk to bth or vice versa
    regime:     str = "thermal"   # one of "thermal" | "kinetic" | "equal"
    Ti_Te_ratio: float = 1      # Ratio Ti / Te

    # v_drift:    float = 1.31e5      # m/s, magnitude (flow toward -x)
    # T_e_eV:     float = 1.84E+03 / 2      # electron fluid temperature
    # T_i_eV:     float = 1.84E+03 / 2       # ion thermal spread on injection

    # Coil params (coil sits at x=0, axis along x)
    I:          float = 2.25e4       # A, reference current when using disk
    dia:        float = 1.0        # m
    wire_eps:   float = 0.0234375   # wire thickness [m], = dx/2 at N = 64; keep fixed if N changes

    # Grid
    # Increasing L softens coil B-field anomaly
    L:          float = 1.5        # m (half-extent, all axes)
    N:          int   = 64        # cells per axis

    # Numerical stability (mirrors coil_2d.py)
    eta_bg:     float = 1.0e-7     # background resistivity (Ohm·m)
    eta_H:      float = 9.0e-6     # hyper-resistivity (Ohm·m^3)
    n_floor_frac: float = 0.05     # n_floor as fraction of n_stream
    substeps:   int   = field(init=False)         # B-field substeps, calculated instead of constant, can save time depending on parameters
    gamma:      float = 5/3         # electron pressure closure constant 

    # disk vs ring configuration
    disk:       bool  = False       # whether to use a ring or a disk 
    r1:         float = 0.1         # inner radius of disk
    r2:         float = 0.6         # outer radius of disk
    n_turns:    int   = 10          # number of turns between this r1 and r2
    scale_down: bool  = True       # Whether or not to scale to ring, this allows for easily managing beta balancing (as it will have same B_throat as ring)

    # Derived — not set by user
    R_coil:     float = field(init=False)   # coil radius (m)
    dx:         float = field(init=False)   # cell width (m)
    m_i:        float = field(init=False)
    rho:        float = field(init=False)   # upstream mass density
    P_ram:      float = field(init=False)   # ram pressure
    P_th:       float = field(init=False)   # thermal pressure
    B_ref:      float = field(init=False)   # |B| at coil throat x = 0
    d_i:        float = field(init=False)   # ion inertial length
    dt:         float = field(init=False)   # outer timestep
    dt_field:   float = field(init=False)   # field timestep
    n_floor:    float = field(init=False)   # absolute density floor
    v_drift:    float = field(init=False)   # drift velocity of plasma
    T_e_eV:     float = field(init=False)   # electron temp
    T_i_eV:     float = field(init=False)   # ion temp
    max_B:      float = field(init=False)   # maximum B value on curl of vector potential (what warpx may see, approximated by our functions)

    ####### TEST PARAMS
    # if wanting to test with no coil, set to False when looking for coil/plasma interaction runs
    no_coil:    bool = True

    # whether to pre-fill with plasma population
    # EXPERIMENTAL, not complete (not tracked in scraping or flux counting)
    prefill: bool = False

    def __post_init__(self):

        if __name__ == "__main__":
            if self.no_coil:
                if _rank == 0:
                    print("[WARNING] Coil deactivated.")
                confirm_or_exit("Continue (y/n): ")

        print("[run parameters]")
        print(f"[regime] {self.regime}")
        print(f"[density] {self.n_stream}")

        aext.POLYWELL_COILS = ['x',1,1]
        xs = np.linspace(-self.L, self.L, self.N + 1)
        dx = xs[1] - xs[0]
        X, Y, Z = np.meshgrid(xs, xs, xs, indexing='ij')
        slice_x = np.s_[:, self.N//2, self.N//2]

        # If we use a disk, the current will be scaled, and this will be stored within the config file
        if self.disk:
            print(f"[coil type] Using disk")
            if self.scale_down:
                disk_Bx, disk_By, disk_Bz, scale = aext.get_B_disk_scaled_by_ring(X, Y, Z, self.I, self.r1, self.r2, self.n_turns, self.dia / 2, dx, dx, dx, wire_eps=self.wire_eps)
            else:
                disk_Bx, disk_By, disk_Bz, scale = aext.get_B_disk(X, Y, Z, self.I, self.r1, self.r2, self.n_turns, self.dia / 2, dx, dx, dx, wire_eps=self.wire_eps)
            ring_Bx, _, _ = aext.get_B_ring(X, Y, Z, self.I, self.dia / 2, dx, dx, dx, wire_eps=self.wire_eps)
            self.I *= scale
            print(f"[Current used in each turn of disk] I_turn = {self.I:.3f} A")
            print(f"Disk vs Ring @ center:\nRing @ center: {np.max(ring_Bx[slice_x])}\nDisk @ center: {np.max(disk_Bx[slice_x])}")
            self.B_ref = np.max(disk_Bx[slice_x])
            self.max_B = np.max(np.sqrt(disk_Bx**2 + disk_By**2 + disk_Bz**2))

        else:
            Bx_ring, By_ring, Bz_ring = aext.get_B_ring(X, Y, Z, self.I, self.dia / 2, dx, dx, dx, wire_eps=self.wire_eps)
            self.B_ref = np.max(Bx_ring[slice_x])
            print(f"[coil type] Using ring")
            self.max_B = np.max(np.sqrt(Bx_ring**2 + By_ring**2 + Bz_ring**2))

        print(f"[B ref] {self.B_ref:.3f} T")

        p_B = self.B_ref**2 / (2 * sc.mu_0)

        run_params = get_run_params(self.regime, self.ratio, self.n_stream, self.beta_tot, p_B)
        self.n_floor  = self.n_floor_frac * self.n_stream

        self.v_drift = run_params["v_drift"]
        Ti_Te = run_params["Ti_Te"]
        # Ti_Te_ratio = Ti / Te, and Ti + Te = Ti_Te (total thermal pressure unchanged)
        self.T_i_eV = Ti_Te * self.Ti_Te_ratio / (1 + self.Ti_Te_ratio)
        self.T_e_eV = Ti_Te / (1 + self.Ti_Te_ratio)

        print("[run parameters]")
        print_params(run_params)
        print(f"[Ti] {self.T_i_eV:.3f} eV")
        print(f"[Te] {self.T_e_eV:.3f} eV")

        self.R_coil = self.dia / 2
        self.dx     = 2 * self.L / self.N

        print(f"[resolution, dx] {self.dx * 100} cm")
        print()

        print("[plasma parameters]")
        # RMS speed
        v_ion = np.sqrt(2 * self.T_i_eV * sc.eV / sc.m_p)
        print(f"[Thermal Speed] {v_ion:.3e} m/s")
        # Cyclotron frequency
        w_ci = E_C * self.B_ref / sc.m_p
        print(f"[Cyclotron frequency] {w_ci:.3e} rad/s")
        # Ion frequency
        w_pi = np.sqrt(self.n_stream * E_C**2 / (EPS0 * sc.m_p))
        print(f"[Plasma frequency] {w_pi:.3e} rad/s")
        self.d_i = sc.c / w_pi
        print(f"[ion inertial length] {self.d_i*100:.3e} cm")
        di_resolution = self.d_i / self.dx
        print(f"[inertial length vs dx] {di_resolution:.3f} d_i/dx")
        if (di_resolution) < 1:
            print("[WARNING] Ion inertial length is not resolved")

        r_i = self.v_drift / w_ci 
        r_ci_thermal = v_ion / w_ci
        print(f"[gyroradius-ram @ B-throat, ram] {r_i*100:.3f} cm")
        print(f"[gyroradius-th @ B-throat, th] {r_ci_thermal*100:.3f} cm")
        print()

        w_ce = E_C * self.B_ref / sc.m_e
        r_e = self.v_drift / w_ce
        print(f"[electron scales, unresolved, not calculated in hybrid] frequency: {w_ce:.3e}, inertial length: {r_e * 100:.3e} cm")
        print()

        print("[time scales]")
        conservative_dt = 1.0 / (50.0 * w_ci)
        dt_field = whistler_dt(self.n_floor, self.dx, self.max_B)
        self.substeps = substeps(conservative_dt, dt_field)
        # No coil -> B stays ~0, so there are no whistlers to resolve
        if self.no_coil:
            self.substeps = 2
        self.dt = conservative_dt
        self.dt_field = dt_field
        print(f"[conservative dt (50*w_ci)] {conservative_dt:3e} s")
        print(f"[conservative b_dt (50*w_ci*{self.substeps})] {dt_field:.3e} s")
        print(f"[substeps] {self.substeps}")
        print()

        # Calculating reference beta values for this run
        self.m_i    = sc.m_p
        self.rho    = self.n_stream * self.m_i
        self.P_ram  = self.rho * self.v_drift**2
        Ti_J = self.T_i_eV * sc.eV
        Te_J = self.T_e_eV * sc.eV
        self.P_th = self.n_stream * (Ti_J + Te_J)
        print("[resulting beta parameters]")
        print(f"[beta_th @ B_ref (throat)]: {self.P_th / p_B:.3f}")
        print(f"[beta_k @ B_ref (throat)]: {self.P_ram / p_B:.3f}")
        print(f"[beta_tot @ B_ref (throat)]: {(self.P_th + self.P_ram) / p_B:.3f}")
        print()

        lambda_d = np.sqrt(sc.epsilon_0 * Ti_J / (self.n_stream * sc.e**2))
        print("[LAMBDA D] ", lambda_d * 100, " cm")

        if self.no_coil:
            print("[WARNING] Coil turned off, free-flowing plasma regime.")
            print()

        if __name__ == "__main__":
            confirm_or_exit("Continue with the above parameters (y/n): ")

if __name__ == "__main__":

    cfg = SingleCoil3DConfig()

    grid = picmi.Cartesian3DGrid(
        number_of_cells=[cfg.N, cfg.N, cfg.N],
        lower_bound=[-cfg.L]*3,
        upper_bound=[cfg.L]*3,
        lower_boundary_conditions=["neumann"]*3,
        upper_boundary_conditions=["neumann"]*3,
        lower_boundary_conditions_particles=["absorbing"] + ["reflecting"]*2,
        upper_boundary_conditions_particles=["absorbing"] + ["reflecting"]*2,
        warpx_max_grid_size=32,
    )

    analytic.POLYWELL_COILS = [('x', 1, 1)]
    if cfg.disk:
        A_external = analytic.build_n_turn_aext_expression(I=cfg.I, a=cfg.r1, b=cfg.r2, n=cfg.n_turns, offset=0.0, wire_eps=cfg.wire_eps)

    else:
        A_external = analytic.build_aext_expressions(I=cfg.I, dia=cfg.dia, offset=0.0, wire_eps=cfg.wire_eps)

    """
    Electron energy equation

    solve_electron_energy_equation: true/false
        Simply a switch, electron temp now evolved with energy equation, but no source/sink

    include_joule_heating: true/false
        adds a Joule-heating source using η_eff = η + η_s. 
        eta_bg would set the heating rate if we don't supply an eta_s

    electron_ion_relaxation_rate: float or str (expression)
        adds Q_ei = Σ 3 n_s k_B ν_ei (Te − Ti,s)
        turns on: <species>.do_temperature_deposition for all charged species

    plasma_resistivity_species: dict[str, float | str] | None= None
        Per-species resistivity overlays added on top of plasma_resistivity in Ohm*m

        may depend on 
            rho_s (the species charge density), 
            rho (total charge density which, by quasineutrality, equals the electron charge density), 
            Te (electron temperature in Kelvin), 
            J (plasma current density magnitude), 
            J_s (the species current density magnitude), 
            B (magnetic field magnitude) and t (time). 
            
        The effective resistivity applied to species s in Ohm’s law, 
        the Joule heating source and the resistive drag is 
        plasma_resistivity + plasma_resistivity_species[s]
    """

    solver = picmi.HybridPICSolver(
        grid=grid,
        Te=cfg.T_e_eV,
        n0=cfg.n_stream,
        gamma=cfg.gamma,
        n_floor=cfg.n_floor,                            # caps 1/n amplification in the deepening cavity
        plasma_resistivity=cfg.eta_bg,                  # TODO, formulation based on inputs or spacially varying
        plasma_hyper_resistivity=cfg.eta_H,             # Ohm·m^3; overdamps grid-Nyquist whistlers
        holmstrom_vacuum_region=True,                   # suppress Hall/pressure terms in the cavity
        substeps=cfg.substeps,                          # clears whistler CFL at peak |B| with small margin (uses anomolous maxB near wire)
        A_external=None if cfg.no_coil else A_external, # Analytic expression of vector potential, A, for B
        do_external_diva_cleaning=False,                # A is analytically div-free,
        # Leaving off until we decide to do source/sinks, we still have Te and Pe diags for free with this version of warpx
        solve_electron_energy_equation=False,            # Allows for Te diagnostics and energy exchanges
    )

    vi_rms = np.sqrt(cfg.T_i_eV * sc.eV / cfg.m_i)
    flux   = cfg.n_stream * cfg.v_drift  # ions / m^2 / s

    ### One-way Maxwellian distribution crossing a plane
    ### IMPROVED DENSITY PRESERVATION, REFLECTING Y/Z HELPS EQUALIZE REGIME COMPARISON
    ### NOTE THERMAL STILL MORE SPARSE THAN KINETIC REGIMES, TRUE BETA LOWER THAN REFERENCE
    ### KINETIC REGIMES ACHIEVE REFERENCE DENSITY
    ### The above are from no-coil runs for base particle flow through the system

    # One-sided flux of a drifting Maxwellian through the injection plane
    # n: reference (two-sided) density; v_d: inward drift speed [m/s]; vi_rms = sqrt(kT/m)
    u = cfg.v_drift / (np.sqrt(2) * vi_rms)                        # drift / thermal ratio
    one_way_flux_value = cfg.n_stream * (cfg.v_drift * (1 + erf(u)) / 2                # drift-carried part
                    + vi_rms * np.exp(-u**2) / np.sqrt(2 * np.pi))  # thermal part
    # Use with gaussian_flux_momentum_distribution=True, directed_velocity = v_d (inward)
    old_flux = flux
    flux = one_way_flux_value
    print("[with one-way formulation / without] ", flux / old_flux)
    print("[one-way Maxwellian distribution applied]")

    stream_i_dist = picmi.UniformFluxDistribution(
        flux=flux,
        flux_normal_axis="x",
        surface_flux_position=cfg.L,
        flux_direction=-1,
        # Below does not influence high kinetic, as one-way approaches v_drift in the v_th ~ 0 limit
        # gaussian_flux_momentum_distribution=False if cfg.regime == "kinetic" else True,
        gaussian_flux_momentum_distribution = True,
        rms_velocity=[vi_rms, vi_rms, vi_rms],
        directed_velocity=[cfg.v_drift, 0.0, 0.0],
    )

    stream_i = picmi.Species(
        particle_type="proton", name="stream_i",
        initial_distribution=stream_i_dist,
        warpx_save_particles_at_xlo = True,
        warpx_save_particles_at_xhi = True,
        # Turned off for reflecting y/z
        # warpx_save_particles_at_ylo = True,
        # warpx_save_particles_at_yhi = True,
        # warpx_save_particles_at_zlo = True,
        # warpx_save_particles_at_zhi = True
    )

    if cfg.prefill:
        bg_dist = picmi.UniformDistribution(
            density=cfg.n_stream,
            rms_velocity=[vi_rms, vi_rms, vi_rms],
            directed_velocity=[-cfg.v_drift, 0.0, 0.0],
        )
        stream_bg = picmi.Species(
            particle_type="proton", name="stream_bg",
            initial_distribution=bg_dist,
        )
    else:
        stream_bg = None

    layout = picmi.PseudoRandomLayout(n_macroparticles_per_cell=4, grid=grid)

    ### COLLISIONS
    # ion_drag = picmi.HybridResistiveDragCollisions(name="ion_drag", species=stream_i)
    # ion_ion_coulomb_collisions = picmi.CoulombCollisions(name="ion-ion", species=[stream_i, stream_i])

    # This ensures we always run for 20us regardless of the standoff
    MAX_STEPS = int((TOTAL_TIME * cfg.L / 1.5 / cfg.dt))
    print(f"[max steps] {MAX_STEPS}")
    PERIOD = max(1, MAX_STEPS // NUM_DIAGS)
    print(f"[diag period] {PERIOD}")
    t_sim = MAX_STEPS * cfg.dt
    print(f"[t sim] {t_sim * 1e6:.3e} us")

    print("[time needed]")
    transits = t_sim * cfg.v_drift / (2 * cfg.L)  # full box crossings
    print(f"[transits] {transits}")

    field_diag = picmi.FieldDiagnostic(
        name="field_diag",
        grid=grid,
        period=PERIOD,
        data_list=["E", "B",
                    'rho_stream_i', "rho", 
                    "J", 
                    "J_displacement", # J_electron
                    "T_stream_i", 
                    "Te", "Pe",     # Te in KELVIN, Pe in PASCAL
                    "part_per_cell", 
                    "divE", "divB"], # added divs for quality control/verification no funky stuff
        warpx_format="openpmd",
        warpx_openpmd_backend="h5",
    )
    part_diag = picmi.ParticleDiagnostic(
        name="part_diag",
        period=PERIOD,
        species=[stream_i, stream_bg] if stream_bg else [stream_i],
        data_list=["x", "y", "z", "ux", "uy", "uz", "weighting"],
        warpx_format="openpmd",
        warpx_openpmd_backend="h5",
    )

    # Boundary scraping diagnostics
    scraping_diag = picmi.ParticleBoundaryScrapingDiagnostic(
        name="boundary_scraping",
        period=PERIOD,
        species=[stream_i],
        data_list=["x", "y", "z", "ux", "uy", "uz", "weighting"],
        warpx_format='openpmd',
        warpx_openpmd_backend='h5',
    )

    field_energy_reduced_diag = picmi.ReducedDiagnostic(
        diag_type="FieldEnergy",
        name="field_energy",
        period=1
    )

    particle_energy_reduced_diag = picmi.ReducedDiagnostic(
        diag_type="ParticleEnergy",
        name="particle_energy",
        period=1
    )

    # CHANGED: Added filtering to smooth currents with a binomial filter 2-pass
    warpx.const_dt = cfg.dt
    sim = picmi.Simulation(
        solver=solver,
        max_steps=MAX_STEPS,
        verbose=True,
        particle_shape="linear",        # recommended for hybrid
        warpx_grid_type="collocated",   # recommended for hybrid, DO NOT CHANGE
        warpx_use_filter=True,          # smooths charge deposition, good for noise reduction
        # warpx_collisions=[ion_drag, ion_ion_coulomb_collisions] # collision list to be added to sim
    )
    sim.add_species(stream_i, layout=layout)
    if stream_bg:
        sim.add_species(stream_bg, layout=layout)
    sim.add_diagnostic(field_diag)
    sim.add_diagnostic(part_diag)
    sim.add_diagnostic(scraping_diag)
    sim.add_diagnostic(field_energy_reduced_diag)
    sim.add_diagnostic(particle_energy_reduced_diag)

    # CUSTOM DIAGNOSTICS TO EVALUATE WHISTLER INSTABILITIES, FIELD PROBE
    def line_probe(name, p0, p1, n_pts, period=1):
        """FieldProbe on a straight line from p0 to p1 (metres), n_pts evenly spaced points.
        Records Ex, Ey, Ez, Bx, By, Bz and |S| at each point every `period` steps.
        interp_order=1 matches the linear particle shape used in the sim."""
        return picmi.ReducedDiagnostic(
            diag_type="FieldProbe", name=name, period=period,
            probe_geometry="Line",
            x_probe=p0[0],  y_probe=p0[1],  z_probe=p0[2],     # line start
            x1_probe=p1[0], y1_probe=p1[1], z1_probe=p1[2],    # line end
            resolution=n_pts,                                  # number of points on the line
            interp_order=1,
        )

    # --- Field probes: every step, point spacing = dx (resolves grid-scale k) ---
    # Axis: upstream -> cavity -> wake (wave echoes, box modes)
    probe_axis   = line_probe("probe_axis",   (-cfg.L, 0.0, 0.0), (cfg.L, 0.0, 0.0), cfg.N + 1)
    # Radial at the coil plane: centre -> wire (y = R_coil) -> side wall (stability corner)
    probe_radial = line_probe("probe_radial", (0.0, 0.0, 0.0),    (0.0, cfg.L, 0.0), cfg.N // 2 + 1)
    # Through the wire, parallel to the axis (highest |B| / lowest n region)
    probe_wire   = line_probe("probe_wire",   (-cfg.L, cfg.R_coil, 0.0), (cfg.L, cfg.R_coil, 0.0), cfg.N + 1)

    for p in (probe_axis, probe_radial, probe_wire):
        sim.add_diagnostic(p)

    from pywarpx.callbacks import installafterstep

    _slab_L   = cfg.dx
    _flux_t, _flux_minus, _flux_plus = [], [], []
    _flux_pc  = {}   # lazily cached

    def count_coil_flux():

        if not _flux_pc:
            _flux_pc["pc"] = sim.particles.get("stream_i")
        pc = _flux_pc["pc"]

        TOTAL_RS = 5

        rs = np.linspace(cfg.R_coil / TOTAL_RS, cfg.R_coil, TOTAL_RS)
        rminus, rplus = np.zeros(TOTAL_RS), np.zeros(TOTAL_RS)

        for pti in pc.iterator(level=0):
            x  = np.array(pti['x'],  copy=False)
            y  = np.array(pti['y'],  copy=False)
            z  = np.array(pti['z'],  copy=False)
            vx = np.array(pti['ux'], copy=False)
            wt = np.array(pti['w'],  copy=False)

            R    = np.sqrt(y**2 + z**2)

            # The disk will have a smaller inner radius, and hence, particles are more likely to be incident 
            # upon the disk, then pass through it, so we provide a reference x slightly in front to capture 
            # incidence at different radii
            if cfg.disk:
                ref_x = cfg.dx 
            else:
                ref_x = 0

            for k, r in enumerate(rs):
                # axial distance within dx, radial distance within current radius
                mask = (np.abs(x - ref_x) < 0.5 * _slab_L) & (R < r)
                if mask.any():
                    vm = vx[mask]; wm = wt[mask]
                    neg = vm < 0
                    # _slab_L = dx
                    rminus[k] += float(np.sum(wm[neg]  * -vm[neg]))  / _slab_L
                    rplus[k]  += float(np.sum(wm[~neg] *  vm[~neg])) / _slab_L

        # MPI AWARE FLUX COUNTING
        if _comm is not None and _size > 1:
            rminus = _comm.reduce(rminus, op=MPI.SUM, root=0) # shape (TOTAL_RS,) on root
            rplus  = _comm.reduce(rplus,  op=MPI.SUM, root=0)

        if _rank == 0:
            step = sim.extension.warpx.getistep(0)
            _flux_t.append(step * cfg.dt)
            _flux_minus.append(rminus)
            _flux_plus.append(rplus)

    installafterstep(count_coil_flux)

    def print_perc_complete():
        if _rank != 0:
            return
        current_step = sim.extension.warpx.getistep(0)
        if current_step % 10 == 0:
            print(f"COMPLETE: {current_step / MAX_STEPS:.2%}")

    installafterstep(print_perc_complete)

    from pywarpx.callbacks import installafterdiagnostics

    def save_cusp_losses():
        if _rank != 0:
            return
        step = sim.extension.warpx.getistep(0)
        # Save only at the dump cadence, plus once at the very end
        if step % PERIOD != 0 and step != MAX_STEPS:
            return
        np.savez("diags/cusp_flux.npz",
                times=np.asarray(_flux_t, dtype=float),
                flux_minus=np.asarray(_flux_minus, dtype=float),
                flux_plus=np.asarray(_flux_plus, dtype=float),
                )
        print(f"[custom diagnostics] saved custom flux and particle count diagnostics")

    installafterdiagnostics(save_cusp_losses)

    # Group output under OUTPUT_DIR/coil_3d/run_* and register the run. run_session
    # chdir's into the run dir (so diagnostics + the cusp-flux callback land inside),
    # marks it completed on clean exit
    from warpx_polywell.db.runs import run_session
    with run_session(__file__, {}):
        if _rank == 0:
            save_cfg_to_json(cfg, '.')
        sim.step()