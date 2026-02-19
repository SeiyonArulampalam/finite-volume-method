import numpy as np
import matplotlib.pyplot as plt

np.set_printoptions(precision=2, linewidth=200)


class DiffusionPDE:
    def __init__(self, ncv, L, kappa, T0, TL):
        self.ncv = ncv  # Number of CVs
        self.L = L  # Length of domain
        self.dx = L / ncv  # Length of each CV
        self.k = kappa  # Conductivity
        self.T0 = T0  # Prescribed temperature at node 0
        self.TL = TL  # Prescribed teperature at the final node
        return

    def source_func(self, x, g0=1.0):
        heat_source = np.zeros(self.ncv)

        # Loop through each CV
        for i in range(len(x) - 1):
            # Node coord for center of CV
            xi = x[i] + 0.5 * self.dx

            # Compute the source term for the CV
            heat_source[i] = g0 * np.cos(xi)

        return heat_source

    def assemble_case1(self, x, g0=1.0):
        # Compute the heat source for each CV
        S = self.source_func(x, g0)

        # System of algabraic equations
        K = np.zeros((self.ncv, self.ncv))
        b = np.zeros(self.ncv)

        # Define the algabraic equation for CV-1
        aw_CV1 = 2 * self.k / self.dx
        ae_CV1 = self.k / self.dx
        ap_CV1 = aw_CV1 + ae_CV1
        bp_CV1 = S[0] * self.dx + aw_CV1 * self.T0
        K[0, 0:2] = np.array([ap_CV1, -ae_CV1])
        b[0] = bp_CV1

        # Define the algabraic equation for CV-N
        aw_CVN = self.k / self.dx
        ae_CVN = 2 * self.k / self.dx
        ap_CVN = aw_CVN + ae_CVN
        bp_CVN = S[0] * self.dx + aw_CVN * self.T0
        K[-1, -2:] = np.array([-aw_CVN, ap_CVN])
        b[-1] = bp_CVN

        # Loop through each interior control volume
        for cv in range(1, self.ncv - 1):
            aw = self.k / self.dx
            ae = self.k / self.dx
            ap = aw + ae
            bp = S[cv] * self.dx

            # Local element formula
            e = np.array([-aw, ap, -ae])

            K[cv, cv - 1 : cv + 2] = e
            b[cv] = bp
        return K, b

    def solve(self, K, b):
        return np.linalg.solve(K, b)

    def plot_solution_case1(self, x, u, g0=1.0):
        fig, ax = plt.subplots()
        x_axis = []  # x pos for the center of each CV
        y_axis = []  # FVM temperature at the CV
        y_axis_analytic = []  # Analytic temp at the CV

        # Define the anlaytic solution for the problem
        u_analytic = lambda x: g0 * (-(1 - np.cos(x)) + (1 - np.cos(1)) * x)

        # Loop through each CV and store the solution
        for i in range(len(x) - 1):
            # Compute the location for the center of the CV
            xi = x[i] + 0.5 * self.dx
            ui = u[i]

            x_axis.append(xi)
            y_axis.append(ui)
            y_axis_analytic.append(u_analytic(xi))

        ax.plot(x_axis, y_axis, "o", label="FVM")
        ax.plot(x_axis, y_axis_analytic, "k-", label="Analytic")
        ax.legend()
        plt.savefig("comparison.jpg", dpi=500)


# Define model params
ncv = 30  # Number of CVs
L = 1.0  # Length of model
kappa = 1.0  # Conductivity
x = np.linspace(0, L, ncv + 1)  # Nodes that define the mesh
T0 = 0.0  # Temperature at the left end
TL = 0.0  # Temperature at the right end

# Solve using ther FVM
model = DiffusionPDE(ncv, L, kappa, T0, TL)
g0 = 10.0  # Define the source term amplitude
K, b = model.assemble_case1(x, g0)  # Assmeble system of equations
u = model.solve(K, b)  # Solution for each interior element
model.plot_solution_case1(x, u, g0)  # Plot numerical vs analytical
