import numpy as np
import scipy.constants as sc
from pywarpx import picmi, warpx
from dataclasses import dataclass, field, asdict
import matplotlib.pyplot as plt
import warpx_polywell.bext.aext as aext
from warpx_polywell.utils.config_coil3d import save_cfg_to_json

C    = sc.c
E_C  = sc.e
M_P  = sc.m_p
M_E  = sc.m_e
EV   = sc.eV
MU0  = 4 * np.pi * 1e-7
EPS0 = sc.epsilon_0
KB_J_EV = 1.602e-19
# NOTE: Benchmarking
MAX_STEPS = 100
TOTAL_TIME = 20e-6
NUM_DIAGS = 100

def get_Ti_Te_for_kinetic(Pb, beta_tot, scale, n):
    Ti_Te = Pb * beta_tot / ((scale + 1) * n * KB_J_EV)
    return Ti_Te

def get_vd_for_thermal(Pb, beta_tot, scale, n):
    vd = np.sqrt(Pb * beta_tot / ((scale + 1) * sc.m_p * n))
    return vd 

def get_vd_from_pth(pth, scale, n):
    vd = np.sqrt(scale * pth / (sc.m_p * n))
    return vd 

def get_Ti_Te_from_pk(pk, scale, n):
    Ti_Te = scale * pk / (n * KB_J_EV)
    return Ti_Te 

def get_pk(n, vd):
    return n * sc.m_p * vd**2 

def get_pth(n, Ti_Te):
    return n * KB_J_EV * Ti_Te

def get_pb(B):
    return B**2 / 2 / sc.mu_0

print(["TESTING FUNCTIONS"])

scale = 1.0
B = 0.0283
n = 1e18
beta_tot = 1.0

Pb = get_pb(B)

print("[KINETIC]")

Ti_Te = get_Ti_Te_for_kinetic(Pb, beta_tot, scale, n)
pth = get_pth(n, Ti_Te)
vd = get_vd_from_pth(pth, scale, n)
pk = get_pk(n, vd)
bk = pk / Pb
bth = pth / Pb
print(f"[vd] {vd:.3e} m/s")
print(f"[Ti_Te] {Ti_Te:.3e} eV")
print(f"[bk] {bk:.3f}")
print(f"[bth] {bth:.3f}")
print(f"[ratio bk / bth] {bk / bth:.3f}")
print(f"[b_tot] {bk + bth:.3f}")

print("[THERMAL]")

vd = get_vd_for_thermal(Pb, beta_tot, scale, n)
pk = get_pk(n, vd)
Ti_Te = get_Ti_Te_from_pk(pk, scale, n)
pth = get_pth(n, Ti_Te)
bk = pk / Pb
bth = pth / Pb
print(f"[vd] {vd:.3e} m/s")
print(f"[Ti_Te] {Ti_Te:.3e} eV")
print(f"[bk] {bk:.3f}")
print(f"[bth] {bth:.3f}")
print(f"[ratio bk / bth] {bk / bth:.3f}")
print(f"[b_tot] {bk + bth:.3f}")

exit()

@dataclass
class SingleCoil3DConfig:

    # Stream params
    n_stream:   float = 1e18     # m^-3
    v_drift:    float = 1.31e5      # m/s, magnitude (flow toward -x)
    T_e_eV:     float = 1.84E+03 / 2      # electron fluid temperature
    T_i_eV:     float = 1.84E+03 / 2       # ion thermal spread on injection

    # Coil params (coil sits at x=0, axis along x)
    I:          float = 2.25e4       # A, reference current when using disk
    dia:        float = 1.0        # m

    # Grid
    # Increasing L softens coil B-field anomaly (eps = dx = L / N)
    L:          float = 1.5        # m (half-extent, all axes)
    N:          int   = 64        # cells per axis

    # Numerical stability (mirrors coil_2d.py)
    eta_bg:     float = 1.0e-7     # background resistivity (Ohm·m)
    eta_coil:   float = 1.0e3      # coil island resistivity (Ohm·m)
    eta_H:      float = 9.0e-6     # hyper-resistivity (Ohm·m^3)
    n_floor_frac: float = 0.05     # n_floor as fraction of n_stream
    substeps:   int   = 2         # B-field substeps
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
    eps:        float = field(init=False)   # wire regularization width (~dx)
    m_i:        float = field(init=False)
    rho:        float = field(init=False)   # upstream mass density
    P_ram:      float = field(init=False)   # ram pressure
    P_th:       float = field(init=False)   # thermal pressure
    B_ref:      float = field(init=False)   # |B| at r_CF
    d_i:        float = field(init=False)   # ion inertial length
    dt:         float = field(init=False)   # outer timestep
    n_floor:    float = field(init=False)   # absolute density floor

    # if wanting to test with no coil
    no_coil:    bool = True

    # whether to pre-fill with plasma population
    prefill: bool = False

    def __post_init__(self):
        aext.POLYWELL_COILS = ['x',1,1]
        xs = np.linspace(-self.L, self.L, self.N)
        dx = xs[1] - xs[0]
        X, Y, Z = np.meshgrid(xs, xs, xs, indexing='ij')
        slice_x = np.s_[:, self.N//2, self.N//2]

        # If we use a disk, the current will be scaled, and this will be stored within the config file
        if self.disk:
            print(f"[coil type] Using disk")
            if self.scale_down:
                disk_Bx, _, _, scale = aext.get_B_disk_scaled_by_ring(X, Y, Z, self.I, self.r1, self.r2, self.n_turns, 0.5, dx, dx, dx)
            else:
                disk_Bx, _, _, scale = aext.get_B_disk(X, Y, Z, self.I, self.r1, self.r2, self.n_turns, 0.5, dx, dx, dx)
            ring_Bx, _, _ = aext.get_B_ring(X, Y, Z, self.I, 0.5, dx, dx, dx)
            self.I *= scale
            print(f"[Current used in each turn of disk] I_turn = {self.I:.3f} A")
            print(f"Disk vs Ring @ center:\nRing @ center: {np.max(ring_Bx[slice_x])}\nDisk @ center: {np.max(disk_Bx[slice_x])}")
            self.B_ref = np.max(disk_Bx[slice_x])

        else:
            Bx_ring, _, _ = aext.get_B_ring(X, Y, Z, self.I, 0.5, dx, dx, dx)
            self.B_ref = np.max(Bx_ring[slice_x])
            print(f"[coil type] Using ring")

        print(f"[B ref] {self.B_ref}")

        MU0 = sc.mu_0

        self.R_coil = self.dia / 2
        self.dx     = 2 * self.L / self.N
        self.eps    = self.dx                        # one cell, matches coil_2d convention

        # RMS speed
        v_ion = np.sqrt(2 * self.T_i_eV * sc.eV / sc.m_p)
        print(f"[vion] {v_ion:.3e} m/s")
        # Cyclotron frequency
        w_ci = E_C * self.B_ref / sc.m_p
        print(f"[w_ci] {w_ci:.3e} rad/s")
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

        w_ce = E_C * self.B_ref / sc.m_e
        r_e = self.v_drift / w_ce
        print(f"[E:ECTRPM SCALES] {w_ce:.3e}, {r_e * 100:.3e} cm")

        conservative_dt = 1.0 / (50.0 * w_ci)
        print(f"[conservative dt (50*w_ci)] {conservative_dt:3e}")
        print(f"[conservative b_dt (50*w_ci*{self.substeps})] {conservative_dt / self.substeps:.3e}")
        self.dt = conservative_dt

        # Calculating reference beta values for this run
        self.m_i    = sc.m_p
        self.rho    = self.n_stream * self.m_i
        self.P_ram  = self.rho * self.v_drift**2
        Ti_J = self.T_i_eV * sc.eV
        Te_J = self.T_e_eV * sc.eV
        self.P_th = self.n_stream * (Ti_J + Te_J)
        p_B = self.B_ref**2 / (2 * MU0)
        print(f"[beta_th @ B_ref (throat)]: {self.P_th / p_B:.3f}")
        print(f"[beta_k @ B_ref (throat)]: {self.P_ram / p_B:.3f}")
        print(f"[beta_tot @ B_ref (throat)]: {(self.P_th + self.P_ram) / p_B:.3f}")

        lambda_d = np.sqrt(sc.epsilon_0 * Ti_J / (self.n_stream * sc.e**2))
        print("LAMBDA D: ", lambda_d * 100, " cm")

        self.n_floor  = self.n_floor_frac * self.n_stream

        print(f"[resolution, dx] {self.dx * 100} cm")

        if self.no_coil:
            print("[WARNING] Coil turned off, free-flowing plasma regime.")

        exit()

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
        # warpx_boundary_u_th = {
        #     "stream_i": np.sqrt(sc.e * cfg.T_i_eV / sc.m_p) / sc.c,
        #     "stream_bg": np.sqrt(sc.e * cfg.T_i_eV / sc.m_p) / sc.c
        # },
        warpx_max_grid_size=32,
    )

    import warpx_polywell.bext.analytic as analytic

    analytic.POLYWELL_COILS = [('x', 1, 1)]
    if cfg.disk:
        A_external = analytic.build_n_turn_aext_expression(I=cfg.I, a=cfg.r1, b=cfg.r2, n=cfg.n_turns, offset=0.0)

    else:
        A_external = analytic.build_aext_expressions(I=cfg.I, dia=cfg.dia, offset=0.0)

    solver = picmi.HybridPICSolver(
        grid=grid,
        Te=cfg.T_e_eV,
        n0=cfg.n_stream,
        gamma=cfg.gamma,
        n_floor=cfg.n_floor,                 # 5% of upstream — caps 1/n amplification in the deepening cavity
        plasma_resistivity=cfg.eta_bg,               # uniform; coil islands emulated via callback
        plasma_hyper_resistivity=cfg.eta_H,         # Ohm·m^3; overdamps grid-Nyquist whistlers at peak |B|~0.13T
        holmstrom_vacuum_region=True,            # suppress Hall/pressure terms in the cavity
        substeps=cfg.substeps,                           # dt_sub ≈ 3e-11 s; clears whistler CFL at peak |B| with ~3x margin
        A_external=None if cfg.no_coil else A_external,
        do_external_diva_cleaning=False,         # A is analytically div-free,
    )

    vi_rms = np.sqrt(cfg.T_i_eV * sc.eV / cfg.m_i)
    flux   = cfg.n_stream * cfg.v_drift  # ions / m^2 / s

    ### TRIED TO ADD GAUSSIAN FLUX MOMENTUM DIST FOR E POT AT INJECTION, FAILED

    if cfg.v_drift == 1e5:
        # Inward one-way particle flux of a drifting Maxwellian (per m^2 per s),
        # so the in-domain density approaches n_stream (verify the doc's convention for flux + drift)
        from scipy.stats import norm
        sigma = np.sqrt(cfg.T_i_eV * sc.eV / cfg.m_i)          # 1D thermal speed
        u     = cfg.v_drift
        old_flux = flux
        flux  = cfg.n_stream * (sigma / np.sqrt(2*np.pi) * np.exp(-u**2 / (2*sigma**2))
                                + u * norm.cdf(u / sigma))
        print("[FLUX CALCULATION OF HIGH THERMAL flux / old flux] ", flux / old_flux)
        print("USING THERMAL FLUX TO ACCOMODATE HIGHER SPREAD")

    stream_i_dist = picmi.UniformFluxDistribution(
        flux=flux,
        flux_normal_axis="x",
        surface_flux_position=cfg.L,
        flux_direction=-1,
        # no need is v_drift is sufficiently high compared to thermal spread, else
        # need to accomodate piling of slow ions at injection plane for high thermal spread
        gaussian_flux_momentum_distribution=True if cfg.v_drift == 1e5 else False,
        rms_velocity=[vi_rms, vi_rms, vi_rms],
        directed_velocity=[-cfg.v_drift, 0.0, 0.0],
    )

    stream_i = picmi.Species(
        particle_type="proton", name="stream_i",
        initial_distribution=stream_i_dist,
        warpx_save_particles_at_xlo = True,
        warpx_save_particles_at_xhi = True,
        warpx_save_particles_at_ylo = True,
        warpx_save_particles_at_yhi = True,
        warpx_save_particles_at_zlo = True,
        warpx_save_particles_at_zhi = True
    )

    if cfg.prefill:
        bg_dist = picmi.UniformDistribution(
            density=cfg.n_stream,
            rms_velocity=[vi_rms, vi_rms, vi_rms],
            directed_velocity=[-cfg.v_drift, 0.0, 0.0],
            fill_in=True
        )
        stream_bg = picmi.Species(
            particle_type="proton", name="stream_bg",
            initial_distribution=bg_dist,
        )
    else:
        stream_bg = None

    layout = picmi.PseudoRandomLayout(n_macroparticles_per_cell=4, grid=grid)

    # This ensures we always run for 20us regardless of the standoff
    # This compensates for slowly drift velocities as well
    MAX_STEPS = int((TOTAL_TIME * cfg.L / 1.5 / cfg.dt))
    print(f"[max steps] {MAX_STEPS}")
    PERIOD = MAX_STEPS // NUM_DIAGS
    print(f"[diag period] {PERIOD}")
    t_sim = MAX_STEPS * cfg.dt
    print(f"[t sim] {t_sim * 1e6:.3e} us")

    print("[time needed]")
    transits = t_sim * cfg.v_drift / (cfg.L / 2)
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
                    "part_per_cell", 
                    "divE", "divB"], # added divs for quality control/verification no funky stuff
        warpx_format="openpmd",
        warpx_openpmd_backend="h5",
    )
    part_diag = picmi.ParticleDiagnostic(
        name="part_diag",
        period=PERIOD,
        species=[stream_i],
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
        particle_shape="linear",
        warpx_grid_type="collocated",   # recommended for hybrid
        warpx_use_filter=True,
    )
    sim.add_species(stream_i, layout=layout)
    if stream_bg:
        sim.add_species(stream_bg, layout=layout)
    sim.add_diagnostic(field_diag)
    sim.add_diagnostic(part_diag)
    sim.add_diagnostic(scraping_diag)
    sim.add_diagnostic(field_energy_reduced_diag)
    sim.add_diagnostic(particle_energy_reduced_diag)

    # #from pywarpx.callbacks import installbeforeesolve
    from pywarpx.callbacks import installafterdeposition, installbeforeEsolve

    _coil_damp_mask = {}

    def damp_current_at_coils():
        try:
            Direction = sim.extension.libwarpx_so.Direction
            contrast = cfg.eta_coil / cfg.eta_bg
            for idir in (0, 1, 2):
                mf = sim.fields.get("current_fp", dir=Direction(idir), level=0)
                factor = _coil_damp_mask.get(idir)
                assert False, "This is running, and catching appropriately"
                if factor is None:
                    xs = mf.mesh("x")
                    ys = mf.mesh("y")
                    zs = mf.mesh("z")
                    X = xs[:, None, None]
                    Y = ys[None, :, None]
                    Z = zs[None, None, :]
                    d2 = X**2 + (np.sqrt(Y**2 + Z**2) - cfg.R_coil)**2
                    g = np.exp(-d2 / cfg.dx**2)
                    factor = 1.0 / (1.0 + contrast * g)
                    _coil_damp_mask[idir] = factor
                    print(f"[coil J] dir {idir}: factor.min = {factor.min():.3e} (cached)")
                arr = mf[...]
                fac = factor.reshape(arr.shape[:3] + (1,) * (arr.ndim - 3))
                mf[...] = arr * fac
        except Exception as e:
            print(f"[damp_current_at_coils] ERROR: {e}")
            raise

    installafterdeposition(damp_current_at_coils)

    from pywarpx.callbacks import installafterstep

    _slab_L   = cfg.dx
    _flux_t, _flux_minus, _flux_plus = [], [], []
    _flux_n   = [0]
    _flux_pc  = {}   # lazily cached

    #### CONVERGIN DIVERGING
    # _fluxes_region, _counts_conv, _counts_div, _raw_counts = {}, {}, {}, {}
    # for label in ('throat', 'annulus', 'total'):
    #     _fluxes_region[label] = [[], []]
    #     _counts_conv[label] = []
    #     _counts_div[label] = []
    #     _raw_counts[label] = []
    #### CONVERGIN DIVERGING

    def count_coil_flux():

        # throat/annulus change depending on ring/disk
        if cfg.disk:
            throat_r = cfg.r1 
            annulus_r = cfg.r2 
        else:
            throat_r = cfg.R_coil 
            annulus_r = cfg.R_coil

        if not _flux_pc:
            _flux_pc["pc"] = sim.particles.get("stream_i")
        pc = _flux_pc["pc"]

        TOTAL_RS = 5

        rs = np.linspace(cfg.R_coil / TOTAL_RS, cfg.R_coil, TOTAL_RS)
        rminus, rplus = [0]*TOTAL_RS, [0]*TOTAL_RS

        flux_region, cur_counts_conv, cur_counts_div, raw_counts = {}, {}, {}, {}

        for label in ('throat', 'annulus', 'total'):
            flux_region[label] = [0, 0]
            cur_counts_conv[label] = 0
            cur_counts_div[label] = 0
            raw_counts[label] = 0

        for pti in pc.iterator(level=0):
            x  = np.array(pti['x'],  copy=False)
            y  = np.array(pti['y'],  copy=False)
            z  = np.array(pti['z'],  copy=False)
            vx = np.array(pti['ux'], copy=False)
            wt = np.array(pti['w'],  copy=False)

            R    = np.sqrt(y**2 + z**2)

            #### CONVERGIN DIVERGING
            # vy = np.array(pti['uy'], copy=False)
            # vz = np.array(pti['uz'], copy=False)
            # # First capture throat vs disk
            # # within width of capture
            # in_x_slab = np.abs(x) < 0.5 * _slab_L
            # # radial distance 
            # # velocity along R (> 0 denotes diverging, < 0 denotes converging)
            # vR = (y * vy + z * vz) / np.maximum(R, 1e-12)
            # in_throat = (in_x_slab) & (R < throat_r)
            # annulus_width = 3 * cfg.dx
            # in_annulus = (in_x_slab) & (R > annulus_r) & (R < (annulus_r + annulus_width))

            # # I want to capture directions of all of the particles incident upon the coil
            # # This will be a sort of "deflection/reflection rate"
            # # We get flux as well from this, may or may not be used
            # # ******************************************************************************
            # # NOTE: this will be roughly equivalent to throat for the ring 
            # # NOTE: This capture regions where the disk turns lie, which is relevant for validity testing (curious about this)
            # # NOTE: Can use throat/annulus parts to determine solely disk regions (subtraction)
            # # ******************************************************************************
            # in_circle = in_x_slab & (R < (annulus_r + annulus_width))

            # for mask, label in [(in_throat, 'throat'), (in_annulus, 'annulus'), (in_circle, 'total')]:
            #     vRm, wm, vxm = vR[mask], wt[mask], vx[mask]
            #     # flux calculation for throat/annulus, leaving and returning
            #     leaving = vxm < 0
            #     flux_region[label][0] += np.sum(wm[leaving] * -vxm[leaving]) / _slab_L
            #     flux_region[label][1] += np.sum(wm[~leaving] * vxm[~leaving]) / _slab_L

            #     # directional counts
            #     conv = vRm < 0
            #     cur_counts_conv[label] += np.sum(wm[conv])
            #     cur_counts_div[label] += np.sum(wm[~conv])

            #     # raw counts for statistics confidence
            #     raw_counts[label] += np.sum(mask)
            #### CONVERGIN DIVERGING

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

        _flux_t.append(_flux_n[0] * cfg.dt)
        _flux_minus.append(rminus)
        _flux_plus.append(rplus)
        _flux_n[0] += 1

        #### CONVERGIN DIVERGING
        # for label in ('throat', 'annulus', 'total'):
        #     _fluxes_region[label][0].append(flux_region[label][0])  # minus (leaving)
        #     _fluxes_region[label][1].append(flux_region[label][1])  # plus (returning)
        #     _counts_conv[label].append(cur_counts_conv[label])
        #     _counts_div[label].append(cur_counts_div[label])
        #     _raw_counts[label].append(raw_counts[label])
        #### CONVERGIN DIVERGING

    installafterstep(count_coil_flux)

    from pywarpx.callbacks import installafterdiagnostics

    def save_cusp_losses():
        np.savez("diags/cusp_flux.npz",
                times=np.asarray(_flux_t, dtype=float),
                flux_minus=np.asarray(_flux_minus, dtype=float),
                flux_plus=np.asarray(_flux_plus, dtype=float),
                #### CONVERGIN DIVERGING
                # flux_throat=np.asarray(_fluxes_region['throat'], dtype=float),
                # flux_annulus=np.asarray(_fluxes_region['annulus'], dtype=float),
                # flux_total=np.asarray(_fluxes_region['total'], dtype=float),
                # conv_throat=np.asarray(_counts_conv['throat'], dtype=float),
                # conv_annulus=np.asarray(_counts_conv['annulus'], dtype=float),
                # conv_total=np.asarray(_counts_conv['total'], dtype=float),
                # div_throat=np.asarray(_counts_div['throat'], dtype=float),
                # div_annulus=np.asarray(_counts_div['annulus'], dtype=float),
                # div_total=np.asarray(_counts_div['total'], dtype=float),
                # raw_counts_throat=np.asarray(_raw_counts['throat'], dtype=float),
                # raw_counts_annulus=np.asarray(_raw_counts['annulus'], dtype=float),
                # raw_counts_total=np.asarray(_raw_counts['total'], dtype=float),
                #### CONVERGIN DIVERGING
                )
        print(f"[custom diagnostics] saved custom flux and particle count diagnostics")

    installafterdiagnostics(save_cusp_losses)

    # Group output under OUTPUT_DIR/coil_3d/run_* and register the run. run_session
    # chdir's into the run dir (so diagnostics + the cusp-flux callback land inside),
    # marks it completed on clean exit, and removes it on failure.
    from warpx_polywell.db.runs import run_session
    with run_session(__file__, {}):
        save_cfg_to_json(cfg, '.')
        sim.step()