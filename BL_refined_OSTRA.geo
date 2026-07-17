SetFactory("OpenCASCADE");

R = 0.5;
H = 1;

// Create the cylinder vertically
Cylinder(1) = {0, 0, 0, 0, 0, H, R};

// --- REFINEMENT LOGIC ---

// Field 1: 
Field[1] = Box;
Field[1].VIn = 0.02;   
Field[1].VOut = 0.04;  
Field[1].ZMin = -0.01;  Field[1].ZMax = 0.15;
Field[1].XMin = -0.55;   Field[1].XMax = 0.55;
Field[1].YMin = -0.55;   Field[1].YMax = 0.55;

// Field 2: 
Field[2] = Box;
Field[2].VIn = 0.02;   
Field[2].VOut = 0.04;
Field[2].ZMin = 0.85;   Field[2].ZMax = 1.01;
Field[2].XMin = -0.55;   Field[2].XMax = 0.55;
Field[2].YMin = -0.55;   Field[2].YMax = 0.55;

// Field 3: Combine them (use the minimum size of either field)
Field[3] = Min;
Field[3].FieldsList = {1, 2};

// Tell Gmsh to use Field 3 as the background mesh size
Background Field = 3;

// CRITICAL: These tell Gmsh NOT to use default point sizes
Mesh.CharacteristicLengthMax = 1.0;
Mesh.CharacteristicLengthMin = 0.02;
Mesh.CharacteristicLengthFactor = 1;
Mesh.CharacteristicLengthExtendFromBoundary = 0;
Mesh.CharacteristicLengthFromPoints = 0;
Mesh.CharacteristicLengthFromCurvature = 0;

// Physical Groups
Physical Surface("top", 1) = {2}; 
Physical Surface("bottom", 2) = {3};    
Physical Surface("side", 3) = {1};   
Physical Volume("fluid", 100) = {1};