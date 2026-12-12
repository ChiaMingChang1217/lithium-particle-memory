"""Spherical, small-strain, constant-modulus electro-chemo-elastic benchmark.

Dimensionless x=r/R, tau=t D/R², theta=c/cmax. Serial execution only.
"""
from dataclasses import dataclass
import numpy as np
from mpi4py import MPI
from petsc4py import PETSc
import ufl
from dolfinx import fem, mesh
from dolfinx.fem.petsc import LinearProblem


@dataclass
class Parameters:
    radius: float = 1e-6
    diffusivity: float = 1.5e-14
    cmax: float = 128000.0
    omega: float = 4.625e-6
    young: float = 30e9
    poisson: float = 0.3
    temperature: float = 298.15
    theta0: float = 0.1

    def __post_init__(self):
        if min(self.radius, self.diffusivity, self.cmax, self.omega,
               self.young, self.temperature) <= 0:
            raise ValueError('Positive physical parameters required')
        if not (-1 < self.poisson < 0.5) or not (0 < self.theta0 < 1):
            raise ValueError('Invalid Poisson ratio or initial concentration')

    @property
    def beta(self):
        return 2*self.young*self.omega**2*self.cmax/(9*(1-self.poisson)*8.314462618*self.temperature)


class Sphere:
    def __init__(self, cells=80, parameters=None):
        if MPI.COMM_WORLD.size != 1:
            raise ValueError('This verification implementation supports one MPI rank')
        if cells < 4:
            raise ValueError('At least four cells required')
        self.p = parameters or Parameters()
        self.domain = mesh.create_interval(MPI.COMM_WORLD, cells, [0., 1.])
        self.V = fem.functionspace(self.domain, ('Lagrange', 1))
        self.x = ufl.SpatialCoordinate(self.domain)[0]
        self.dx = ufl.Measure('dx', domain=self.domain, metadata={'quadrature_degree': 6})
        facets = mesh.locate_entities_boundary(self.domain, 0, lambda x: np.isclose(x[0], 1))
        tags = mesh.meshtags(self.domain, 0, facets, np.full(len(facets), 1, dtype=np.int32))
        self.ds = ufl.Measure('ds', domain=self.domain, subdomain_data=tags)
        self.coords = self.V.tabulate_dof_coordinates()[:, 0]
        self.order = np.argsort(self.coords)

    def integral(self, expression):
        return fem.assemble_scalar(fem.form(expression*self.x**2*self.dx)).real

    def initial(self, function=None):
        c = fem.Function(self.V)
        c.interpolate(function or (lambda x: np.full(x.shape[1], self.p.theta0)))
        return c

    def advance(self, initial, tau_end, steps, inward_flux=0., feedback=False, observer=None):
        """inward_flux = j_in R/(D cmax); positive means lithiation."""
        if tau_end <= 0 or steps < 1:
            raise ValueError('Positive duration and steps required')
        old, guess = fem.Function(self.V), fem.Function(self.V)
        old.x.array[:] = initial.x.array
        dt = tau_end/steps
        trial, test = ufl.TrialFunction(self.V), ufl.TestFunction(self.V)
        beta = self.p.beta if feedback else 0.
        a = (trial*test + dt*(1+beta*guess)*trial.dx(0)*test.dx(0))*self.x**2*self.dx
        L = old*test*self.x**2*self.dx + dt*inward_flux*test*self.ds(1)
        problem = LinearProblem(a, L, petsc_options_prefix='diffusion_',
                                petsc_options={'ksp_type':'preonly','pc_type':'lu'})
        m0 = self.integral(old)
        history = []
        for k in range(1, steps+1):
            guess.x.array[:] = old.x.array
            for iteration in range(100):
                result = problem.solve()
                if problem.solver.getConvergedReason() <= 0:
                    raise RuntimeError('PETSc diffusion failure')
                error = np.max(np.abs(result.x.array-guess.x.array))
                guess.x.array[:] = result.x.array
                if error < 1e-12:
                    break
            else:
                raise RuntimeError('Picard failed; reduce timestep')
            if np.min(guess.x.array) <= 0 or np.max(guess.x.array) >= 1:
                raise ValueError('Concentration outside (0,1); reduce duration/flux; no clipping')
            old.x.array[:] = guess.x.array
            t = k*dt
            mass = self.integral(old)
            history.append([t, 3*mass, mass-m0-inward_flux*t, iteration+1])
            if observer is not None:
                observer(k, t, old, history[-1])
        return old, np.asarray(history)

    def mechanics(self, concentration):
        """Solve independent radial elasticity. u/R unknown; stresses / E."""
        nu = self.p.poisson
        lam, mu = nu/((1+nu)*(1-2*nu)), 1/(2*(1+nu))
        e = self.p.omega*self.p.cmax*(concentration-self.p.theta0)/3
        u, v = ufl.TrialFunction(self.V), ufl.TestFunction(self.V)
        def strain(w):
            return ufl.as_vector((w.dx(0), w/self.x, w/self.x))
        eu, ev = strain(u), strain(v)
        a = (2*mu*ufl.dot(eu, ev)+lam*sum(eu)*sum(ev))*self.x**2*self.dx
        L = (2*mu+3*lam)*e*sum(ev)*self.x**2*self.dx
        center = fem.locate_dofs_geometrical(self.V, lambda x: np.isclose(x[0],0))
        bc = fem.dirichletbc(PETSc.ScalarType(0), center, self.V)
        problem = LinearProblem(a,L,bcs=[bc],petsc_options_prefix='elasticity_',
                                petsc_options={'ksp_type':'preonly','pc_type':'lu'})
        displacement = problem.solve()
        if problem.solver.getConvergedReason() <= 0:
            raise RuntimeError('PETSc mechanics failure')
        return displacement

    def fields(self, c):
        """Exact elasticity reconstruction for piecewise-linear concentration."""
        r = self.coords[self.order]
        theta = c.x.array[self.order].copy()
        delta = theta-self.p.theta0
        integral = np.zeros_like(r)
        for i in range(1,len(r)):
            lo, hi = r[i-1:i+1]
            slope = (delta[i]-delta[i-1])/(hi-lo)
            intercept = delta[i-1]-slope*lo
            integral[i] = integral[i-1]+intercept*(hi**3-lo**3)/3+slope*(hi**4-lo**4)/4
        q = np.empty_like(r)
        q[0], q[1:] = delta[0]/3, integral[1:]/r[1:]**3
        p = self.p
        B = p.young*p.omega*p.cmax/(3*(1-p.poisson))
        sr = 2*B*(integral[-1]-q)
        st = B*(2*integral[-1]+q-delta)
        ur = p.omega*p.cmax/(3*(1-p.poisson))*((1+p.poisson)*q+2*(1-2*p.poisson)*integral[-1])*r
        return {'x':r,'theta':theta,'sigma_r_Pa':sr,'sigma_t_Pa':st,
                'sigma_h_Pa':(sr+2*st)/3,'von_mises_Pa':abs(sr-st),'u_m':ur*p.radius}
