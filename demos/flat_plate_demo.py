# Flat plate demo (Kirchhoff–Love shell, SVK material)
# Based on your Scordelis–Lo roof script, but with a rectangular flat surface.

from tIGAr import *
from tIGAr.NURBS import *
from ShNAPr.kinematics import *
from ShNAPr.SVK import *
from igakit.cad import *
import math
from numpy import linspace, array

####### Parameters #######
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--Nel', dest='Nel', default=32,
                    help="Number of elements along one side of domain.")
parser.add_argument('--p', dest='p', default=3,
                    help="Polynomial degree of basis; must be > 1.")
parser.add_argument('--Lx', dest='Lx', default=10.0, type=float,
                    help="Plate length in x.")
parser.add_argument('--Lz', dest='Lz', default=10.0, type=float,
                    help="Plate length in z.")
args = parser.parse_args()

p   = int(args.p)
Nel = int(args.Nel)
Lx  = float(args.Lx)
Lz  = float(args.Lz)

# Material / thickness / load
h_th = Constant(0.10)         # thickness
E    = Constant(2.1e11)       # Young's modulus (Pa), example steel
nu   = Constant(0.3)          # Poisson's ratio
q    = Constant(1.0e4)        # areal force density (N/m^2), downward

####### Geometry creation (flat rectangle) #######
# Keep the same convention as your roof script: y is vertical.
# Build two lines along x at z=0 and z=Lz, then ruled surface between them.
if (mpirank == 0):
    print("Creating flat plate geometry with igakit...")

C = line([0.0, 0.0, 0.0], [Lx, 0.0, 0.0])       # bottom edge (z=0)
T = line([0.0, 0.0, Lz],  [Lx, 0.0, Lz])        # top edge (z=Lz)
S = ruled(C, T)                                  # flat ruled surface

# Elevate to KL-compatible degrees (same pattern as roof demo)
S.elevate(0, p-2)
S.elevate(1, p-1)

# Uniform h-refinement to Nel x Nel
newKnots = linspace(0, 1, Nel+1)[1:-1]
S.refine(0, newKnots)
S.refine(1, newKnots)

####### Spline setup #######
if (mpirank == 0):
    print("Creating spline...")

splineMesh     = NURBSControlMesh(S, useRect=False)
splineGenerator = EqualOrderSpline(3, splineMesh)  # 3 displacement fields

# ---- Clamped edges on all four sides ----
# Clamp = fix all three displacement components on every boundary side
for field in range(0, 3):
    scalarSpline = splineGenerator.getScalarSpline(field)
    for parametricDirection in [0, 1]:
        for side in [0, 1]:
            sideDofs = scalarSpline.getSideDofs(parametricDirection, side)
            splineGenerator.addZeroDofs(field, sideDofs)

####### Analysis #######
if (mpirank == 0):
    print("Performing analysis...")

spline = ExtractedSpline(splineGenerator, 2*p)

# Kinematics
y_hom = Function(spline.V)              # unknown displacements (homogeneous)
X     = spline.F                        # reference midsurface mapping
x     = X + spline.rationalize(y_hom)   # current configuration

# Internal energy density (SVK, KL)
Wint = surfaceEnergyDensitySVK(spline, X, x, E, nu, h_th) * spline.dx

# Test function
z_hom = TestFunction(spline.V)
z     = spline.rationalize(z_hom)

# Residual and tangent
dWint = derivative(Wint, y_hom, z_hom)
f     = as_vector([Constant(0.0), -q, Constant(0.0)])  # downward along y
res   = dWint - inner(f, z) * spline.dx
Dres  = derivative(res, y_hom)

# Linearized (geometrically linear) solve: one Newton step from zero
spline.solveLinearVariationalProblem(Dres == -res, y_hom)

####### Output & QoI #######
# Central (midpoint) vertical displacement (y-component),
# normalized by weight function (homogeneous coord) like in your demo.
xi  = array([0.5, 0.5])
w_c = -y_hom(xi)[1] / spline.cpFuncs[3](xi)  # negative means downward
print("Center deflection (y) = {:.6e} m".format(w_c))

# Write fields to VTK
for i in range(0, 3+1):
    name = "F"+str(i)
    spline.cpFuncs[i].rename(name, name)
    File("results/"+name+"-file.pvd") << spline.cpFuncs[i]

y_hom_split = y_hom.split()
for i in range(0, 3):
    name = "y"+str(i)
    y_hom_split[i].rename(name, name)
    File("results/"+name+"-file.pvd") << y_hom_split[i]

# ParaView visualization is identical to your notes in the roof example.
