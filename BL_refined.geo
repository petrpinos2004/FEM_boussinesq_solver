SetFactory("OpenCASCADE");

R = 0.15;
H = 0.3;

// Create the cylinder vertically
Cylinder(1) = {0, 0, 0, 0, 0, H, R};

// --- REFINEMENT LOGIC ---

// Field 1: Refinement at the BOTTOM (z = 0 to 0.02)
Field[1] = Box;
Field[1].VIn = 0.004;   // 4mm size inside the box
Field[1].VOut = 0.02;   // 20mm size everywhere else
Field[1].ZMin = -0.01;  Field[1].ZMax = 0.02;
Field[1].XMin = -0.2;   Field[1].XMax = 0.2;
Field[1].YMin = -0.2;   Field[1].YMax = 0.2;

// Field 2: Refinement at the TOP (z = 0.28 to 0.31)
Field[2] = Box;
Field[2].VIn = 0.004;   // 4mm size inside the box
Field[2].VOut = 0.02;
Field[2].ZMin = 0.28;   Field[2].ZMax = 0.31;
Field[2].XMin = -0.2;   Field[2].XMax = 0.2;
Field[2].YMin = -0.2;   Field[2].YMax = 0.2;

// Field 3: Combine them (use the minimum size of either field)
Field[3] = Min;
Field[3].FieldsList = {1, 2};

// Tell Gmsh to use Field 3 as the background mesh size
Background Field = 3;

// CRITICAL: These tell Gmsh NOT to use default point sizes
Mesh.CharacteristicLengthExtendFromBoundary = 0;
Mesh.CharacteristicLengthFromPoints = 0;
Mesh.CharacteristicLengthFromCurvature = 0;

// Physical Groups
Physical Surface("bottom", 1) = {2}; 
Physical Surface("top", 2) = {3};    
Physical Surface("side", 3) = {1};   
Physical Volume("fluid", 100) = {1};