"""Finite spherical chemo-viscoelasticity; diagonal/coaxial kinematics only.

Two compressible neo-Hookean branches with multiplicative viscous stretches.
The g=1 limit reproduces legacy_finite_model.py exactly. See reports/MODEL.md.
"""
import numpy as np
import ufl
import basix.ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import NonlinearProblem
from mpi4py import MPI
from model import Parameters

RGAS = 8.314462618
FARADAY = 96485.33212


class ViscoSphere:
    def __init__(self, cells, parameters, equilibrium_ratio=0.5, relaxation_s=30.,
                 feedback=True, fixed_surface_stretch=None):
        if MPI.COMM_WORLD.size != 1:
            raise ValueError('Use independent serial processes, not MPI ranks')
        if not (0 < equilibrium_ratio <= 1) or relaxation_s <= 0 or cells < 4:
            raise ValueError('Require 0<g<=1, tau>0, cells>=4')
        self.p, self.g, self.tau, self.feedback = parameters, equilibrium_ratio, relaxation_s, feedback
        p, g = parameters, equilibrium_ratio
        self.domain = mesh.create_interval(MPI.COMM_WORLD, cells, [0., 1.])
        # Keep the zero-weight branch domain-aware in the elastic limit and reuse
        # compiled forms across parameter points instead of recompiling each g/tau.
        g = fem.Constant(self.domain, float(equilibrium_ratio))
        tau_c = fem.Constant(self.domain, float(relaxation_s))
        elems = [basix.ufl.element('Lagrange', 'interval', d) for d in (2, 1, 1)]
        elems += [basix.ufl.element('DG', 'interval', 1) for _ in range(2)]
        self.V = fem.functionspace(self.domain, basix.ufl.mixed_element(elems))
        self.state, self.old = fem.Function(self.V), fem.Function(self.V)
        w, z, eta, a, b = ufl.split(self.state)
        _, zo, _, ao, bo = ufl.split(self.old)
        v, h, q, va, vb = ufl.TestFunctions(self.V)
        self.x = x = ufl.SpatialCoordinate(self.domain)[0]
        self.dx = dx = ufl.Measure('dx', domain=self.domain, metadata={'quadrature_degree': 8})
        right = mesh.locate_entities_boundary(self.domain, 0, lambda x: np.isclose(x[0], 1))
        tags = mesh.meshtags(self.domain, 0, right, np.ones(len(right), dtype=np.int32))
        ds = ufl.Measure('ds', domain=self.domain, subdomain_data=tags)
        theta = ufl.variable(ufl.exp(z))
        lr, lt = ufl.variable(1+w.dx(0)), ufl.variable(1+w/x)
        js = 1+p.omega*p.cmax*(theta-p.theta0)
        sr, st = lr/js**(1/3), lt/js**(1/3)
        er, et = sr/ufl.exp(a), st/ufl.exp(b)
        mu = 1/(2*(1+p.poisson))
        lam = p.poisson/((1+p.poisson)*(1-2*p.poisson))

        def nh(r, t):
            logj = ufl.ln(r*t*t)
            return mu/2*(r*r+2*t*t-3)-mu*logj+lam/2*logj**2

        psi = js*(g*nh(sr, st)+(1-g)*nh(er, et))
        pr, pt2 = ufl.diff(psi, lr), ufl.diff(psi, lt)
        mech = p.young/(RGAS*p.temperature*p.cmax)*ufl.diff(psi, theta)
        active_mech = mech if feedback else 0*theta
        # Normalized branch Kirchhoff forces per swollen volume; compliance flow.
        tr = mu*(er*er-1)+lam*ufl.ln(er*et*et)
        tt = mu*(et*et-1)+lam*ufl.ln(er*et*et)
        adot = (tr-2*p.poisson*tt)/tau_c
        bdot = (tt-p.poisson*(tr+tt))/tau_c
        self.dt = fem.Constant(self.domain, 1.)  # physical seconds
        self.flux = fem.Constant(self.domain, 0.)
        dtD = self.dt*p.diffusivity/p.radius**2
        residual = ((pr*v.dx(0)+pt2*v/x)*x*x*dx
                    + ((theta-ufl.exp(zo))*h+dtD*theta/lr**2*eta.dx(0)*h.dx(0))*x*x*dx
                    - dtD*self.flux*h*ds(1)
                    + (eta-z-active_mech)*q*x*x*dx
                    + ((a-ao-self.dt*adot)*va+2*(b-bo-self.dt*bdot)*vb)*x*x*dx)
        W, _ = self.V.sub(0).collapse()
        zero = fem.Function(W)
        left = mesh.locate_entities_boundary(self.domain, 0, lambda x: np.isclose(x[0], 0))
        bcs = [fem.dirichletbc(zero, fem.locate_dofs_topological((self.V.sub(0), W), 0, left), self.V.sub(0))]
        if fixed_surface_stretch is not None:
            imposed = fem.Function(W)
            imposed.interpolate(lambda x: (fixed_surface_stretch-1)*x[0])
            bcs.append(fem.dirichletbc(imposed, fem.locate_dofs_topological((self.V.sub(0), W), 0, right), self.V.sub(0)))
        self.problem = NonlinearProblem(residual, self.state, bcs=bcs,
            petsc_options_prefix='visco_', petsc_options={
                'snes_type':'newtonls', 'snes_linesearch_type':'bt',
                'snes_rtol':1e-10, 'snes_atol':1e-12, 'snes_max_it':50,
                'ksp_type':'preonly', 'pc_type':'lu'})
        self.theta, self.lr, self.lt, self.js = theta, lr, lt, js
        self.energy = p.young*psi+RGAS*p.temperature*p.cmax*theta*(z-1)
        self.visc_diss = p.young*js*(1-g)*(tr*adot+2*tt*bdot)
        self.diff_diss = RGAS*p.temperature*p.cmax*p.diffusivity/p.radius**2*theta/lr**2*eta.dx(0)**2
        # Split the solved P1 chemical potential: eta-z is the weakly projected
        # mechanical contribution used by transport. Avoid differentiating DG stress.
        flux_scale = -p.diffusivity*p.cmax/p.radius*theta/lr**2
        self.expressions = dict(theta=theta, radial_stretch=lr, hoop_stretch=lt,
            J=lr*lt**2, Js=js, Je_branch=er*et**2,
            sigma_r_Pa=p.young*pr*lr/(lr*lt**2),
            sigma_t_Pa=p.young*pt2*lt/(2*lr*lt**2),
            viscous_log_r=a, viscous_log_t=b, mu_over_RT=eta,
            mechanical_mu_constitutive=mech, mechanical_mu_projected=eta-z,
            flux_total_mol_m2_s=flux_scale*eta.dx(0),
            flux_mixing_mol_m2_s=flux_scale*z.dx(0),
            flux_mechanical_mol_m2_s=flux_scale*(eta-z).dx(0),
            viscous_dissipation_W_m3=self.visc_diss)
        pts = np.array([[.1127016653792583], [.5], [.8872983346207417]])
        self._cells = np.arange(self.domain.topology.index_map(1).size_local, dtype=np.int32)
        self._profile_expr = {key:fem.Expression(expr, pts)
                              for key,expr in dict(x_reference=x, **self.expressions).items()}
        self._metric_forms = {key:fem.form(expr*x*x*dx) for key,expr in dict(
            theta=theta, theta2=theta*theta, energy=self.energy,
            visc=self.visc_diss, diff=self.diff_diss).items()}
        self.set_uniform(p.theta0)

    def set_uniform(self, theta, stretch=None):
        if stretch is None:
            stretch = (1+self.p.omega*self.p.cmax*(theta-self.p.theta0))**(1/3)
        self.state.sub(0).interpolate(lambda x: (stretch-1)*x[0])
        for sub in (1, 2):
            self.state.sub(sub).interpolate(lambda x: np.full(x.shape[1], np.log(theta)))
        for sub in (3, 4):
            self.state.sub(sub).interpolate(lambda x: np.zeros(x.shape[1]))
        self.state.x.scatter_forward()
        self.old.x.array[:] = self.state.x.array

    def integral(self, expr):
        return float(fem.assemble_scalar(fem.form(expr*self.x**2*self.dx)))

    def profile(self):
        out = {key:expr.eval(self.domain, self._cells).reshape(-1)
               for key,expr in self._profile_expr.items()}
        order = np.argsort(out['x_reference'])
        return {key: value[order] for key, value in out.items()}

    def metrics(self):
        prof = self.profile()
        w = self.state.sub(0).collapse()
        coord = w.function_space.tabulate_dof_coordinates()[:, 0]
        surface = float(w.x.array[np.argmax(coord)])
        nodal = np.exp(self.state.sub(1).collapse().x.array)
        values = {key:float(fem.assemble_scalar(form)) for key,form in self._metric_forms.items()}
        mean = 3*values['theta']
        factor = 4*np.pi*self.p.radius**3
        return dict(mean_theta=mean, concentration_contrast=float(np.ptp(nodal)),
            concentration_std=np.sqrt(max(0., 3*values['theta2']-mean**2)),
            surface_displacement_m=surface*self.p.radius, volume_ratio=(1+surface)**3,
            min_J=float(min(prof['J'])), min_Js=float(min(prof['Js'])),
            min_stretch=float(min(min(prof['radial_stretch']), min(prof['hoop_stretch']))),
            min_theta=float(min(nodal)), max_theta=float(max(nodal)),
            max_abs_stress_Pa=float(max(np.max(np.abs(prof['sigma_r_Pa'])), np.max(np.abs(prof['sigma_t_Pa'])))),
            max_tensile_stress_Pa=float(max(0., max(prof['sigma_r_Pa']), max(prof['sigma_t_Pa']))),
            energy_J=factor*values['energy'],
            viscous_dissipation_W=factor*values['visc'],
            diffusion_dissipation_W=factor*values['diff'])

    def step(self, seconds, current_A):
        if seconds <= 0:
            raise ValueError('Positive time step required')
        self.old.x.array[:] = self.state.x.array
        self.dt.value = seconds
        p = self.p
        self.flux.value = current_A/(4*np.pi*p.radius*FARADAY*p.diffusivity*p.cmax)
        try:
            self.problem.solve()
            if self.problem.solver.getConvergedReason() <= 0:
                raise RuntimeError(f'SNES reason {self.problem.solver.getConvergedReason()}')
            m = self.metrics()
            if not all(np.isfinite(list(m.values()))) or min(m['min_J'], m['min_Js'], m['min_stretch'], m['min_theta']) <= 0 or m['max_theta'] >= 1:
                raise RuntimeError('Inadmissible deformation/concentration')
            return m
        except Exception:
            self.state.x.array[:] = self.old.x.array
            self.state.x.scatter_forward()
            raise
