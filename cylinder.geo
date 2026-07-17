// Define parameters
radius = 0.15;
length = 0.3;
lc = 0.02; // Characteristic length (mesh size)

SetFactory("OpenCASCADE");

// 1. Create Cylinder (x, y, z, dx, dy, dz, radius)
Cylinder(1) = {0, 0, 0, length, 0, 0, radius};

// 2. Mesh refinement (optional)
Mesh.CharacteristicLengthMax = lc;

// 3. Define Physical Groups (for boundary conditions in solvers)
// Cylinder surface (side)
Physical Surface("cylinder_side", 10) = {1};
// End caps
Physical Surface("inlet", 11) = {2};
Physical Surface("outlet", 12) = {3};
// Volume
Physical Volume("fluid", 100) = {1};

// 4. Mesh
Mesh 3;
