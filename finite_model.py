"""Reference-configuration spherical chemo-hyperelasticity, serial DOLFINx.

See reports/FINITE_MODEL.md for constitutive assumptions and units.
"""
import numpy as np
import ufl
import basix.ufl
from mpi4py import MPI
from dolfinx import fem, mesh
from dolfinx.fem.petsc import NonlinearProblem
from model import Parameters


class FiniteSphere:
    def __init__(self, cells=40, parameters=None, feedback=True):
        if MPI.COMM_WORLD.size != 1:
            raise ValueError('Serial runs only')
        self.p = parameters or Parameters(radius=4.096704379531777e-6, theta0=1e-4)
        p = self.p
        self.domain = mesh.create_interval(MPI.COMM_WORLD, cells, [0., 1.])
        element = basix.ufl.mixed_element([
            basix.ufl.element('Lagrange', 'interval', degree) for degree in (2, 1, 1)])
        self.V = fem.functionspace(self.domain, element)
        self.state, self.old = fem.Function(self.V), fem.Function(self.V)
        w, z, eta = ufl.split(self.state)
        _, zo, _ = ufl.split(self.old)
        v, h, q = ufl.TestFunctions(self.V)
        self.x = x = ufl.SpatialCoordinate(self.domain)[0]
        self.dx = dx = ufl.Measure('dx', domain=self.domain, metadata={'quadrature_degree': 8})
        facets = mesh.locate_entities_boundary(self.domain, 0, lambda x: np.isclose(x[0], 1))
        tags = mesh.meshtags(self.domain, 0, facets, np.ones(len(facets), dtype=np.int32))
        ds = ufl.Measure('ds', domain=self.domain, subdomain_data=tags)
        theta = ufl.variable(ufl.exp(z))
        lr, lt = ufl.variable(1+w.dx(0)), ufl.variable(1+w/x)
        js = 1+p.omega*p.cmax*(theta-p.theta0)
        je = lr*lt**2/js
        mu, lam = 1/(2*(1+p.poisson)), p.poisson/((1+p.poisson)*(1-2*p.poisson))
        we = mu/2*((lr**2+2*lt**2)/js**(2/3)-3)-mu*ufl.ln(je)+lam/2*ufl.ln(je)**2
        psi = js*we  # normalized by E; per initial reference volume
        pr, pt2 = ufl.diff(psi, lr), ufl.diff(psi, lt)
        gamma = p.young/(8.314462618*p.temperature*p.cmax)
        mechmu = gamma*ufl.diff(psi, theta) if feedback else 0
        self.dt = fem.Constant(self.domain, 1.)
        self.flux = fem.Constant(self.domain, 0.)
        residual = ((pr*v.dx(0)+pt2*v/x)*x**2*dx
                    + ((theta-ufl.exp(zo))*h+self.dt*theta/lr**2*eta.dx(0)*h.dx(0))*x**2*dx
                    - self.dt*self.flux*h*ds(1)
                    + (eta-z-mechmu)*q*x**2*dx)
        W, _ = self.V.sub(0).collapse()
        zero = fem.Function(W)
        left = mesh.locate_entities_boundary(self.domain, 0, lambda x: np.isclose(x[0], 0))
        dofs = fem.locate_dofs_topological((self.V.sub(0), W), 0, left)
        bc = fem.dirichletbc(zero, dofs, self.V.sub(0))
        self.problem = NonlinearProblem(residual, self.state, bcs=[bc],
            petsc_options_prefix='finite_', petsc_options={
                'snes_type':'newtonls', 'snes_linesearch_type':'bt',
                'snes_rtol':1e-10, 'snes_atol':1e-12, 'snes_max_it':80,
                'ksp_type':'preonly', 'pc_type':'lu'})
        self.theta, self.lr, self.lt, self.je = theta, lr, lt, je
        self.expressions = dict(theta=theta, radial_stretch=lr, hoop_stretch=lt,
            J=lr*lt**2, Je=je, sigma_r_Pa=p.young*pr*lr/(lr*lt**2),
            sigma_t_Pa=p.young*pt2*lt/(2*lr*lt**2), mu_over_RT=eta)
        self.energy = p.young*psi+8.314462618*p.temperature*p.cmax*theta*(z-1)
        self.set_uniform(p.theta0)

    def set_uniform(self, theta):
        stretch = (1+self.p.omega*self.p.cmax*(theta-self.p.theta0))**(1/3)
        self.state.sub(0).interpolate(lambda x: (stretch-1)*x[0])
        for sub in (1, 2):
            self.state.sub(sub).interpolate(lambda x: np.full(x.shape[1], np.log(theta)))
        self.state.x.scatter_forward()
        self.old.x.array[:] = self.state.x.array

    def integral(self, expression):
        return float(fem.assemble_scalar(fem.form(expression*self.x**2*self.dx)))

    def profile(self):
        # Interior Gauss points avoid the removable r=0 hoop-stretch singularity.
        pts = np.array([[.1127016653792583], [.5], [.8872983346207417]])
        cells = np.arange(self.domain.topology.index_map(1).size_local, dtype=np.int32)
        out = {'x_reference': fem.Expression(self.x, pts).eval(self.domain, cells).reshape(-1)}
        for name, expr in self.expressions.items():
            out[name] = fem.Expression(expr, pts).eval(self.domain, cells).reshape(-1)
        order = np.argsort(out['x_reference'])
        return {key: value[order] for key, value in out.items()}

    def metrics(self):
        prof = self.profile()
        w = self.state.sub(0).collapse()
        coord = w.function_space.tabulate_dof_coordinates()[:, 0]
        surface = float(w.x.array[np.argmax(coord)])
        nodal_theta = np.exp(self.state.sub(1).collapse().x.array)
        return dict(mean_theta=3*self.integral(self.theta),
            surface_displacement_m=surface*self.p.radius, volume_ratio=(1+surface)**3,
            min_J=float(min(prof['J'])), min_theta=float(min(nodal_theta)),
            max_theta=float(max(nodal_theta)),
            max_abs_stress_Pa=float(max(np.max(np.abs(prof['sigma_r_Pa'])), np.max(np.abs(prof['sigma_t_Pa'])))),
            energy_J=4*np.pi*self.p.radius**3*self.integral(self.energy))

    def step(self, seconds, current_A):
        self.old.x.array[:] = self.state.x.array
        self.dt.value = seconds*self.p.diffusivity/self.p.radius**2
        self.flux.value = current_A/(4*np.pi*self.p.radius*96485.33212*self.p.diffusivity*self.p.cmax)
        try:
            self.problem.solve()
            if self.problem.solver.getConvergedReason() <= 0:
                raise RuntimeError(f'SNES did not converge: reason={int(self.problem.solver.getConvergedReason())}, '
                                   f'iterations={self.problem.solver.getIterationNumber()}, '
                                   f'residual={self.problem.solver.getFunctionNorm():.6e}')
            metrics = self.metrics()
            if not all(np.isfinite(list(metrics.values()))) or metrics['min_J'] <= 0 or metrics['min_theta'] <= 0 or metrics['max_theta'] >= 1:
                raise RuntimeError('State outside admissible elastic/insertion domain')
            return metrics
        except Exception:
            self.state.x.array[:] = self.old.x.array
            self.state.x.scatter_forward()
            raise
