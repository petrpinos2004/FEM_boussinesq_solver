SetFactory("OpenCASCADE");

R = 0.5; 
H = 1.0; 

Cylinder(1) = {0, 0, 0, 0, 0, H, R};

// --- THE SWEET SPOT ---
// Aiming for ~40,000 - 50,000 elements total
V_fine = 0.035;   // 3.5% of height
V_bulk = 0.12;    // 12% of height

Field[1] = Box;
Field[1].VIn = V_fine;   
Field[1].VOut = V_bulk;  
Field[1].ZMin = -0.05;  Field[1].ZMax = 0.08; // Bottom layer
Field[1].XMin = -0.7;   Field[1].XMax = 0.7;
Field[1].YMin = -0.7;   Field[1].YMax = 0.7;

Field[2] = Box;
Field[2].VIn = V_fine;
Field[2].VOut = V_bulk;
Field[2].ZMin = 0.92;   Field[2].ZMax = 1.05; // Top layer
Field[2].XMin = -0.7;   Field[2].XMax = 0.7;
Field[2].YMin = -0.7;   Field[2].YMax = 0.7;

Field[3] = Min;
Field[3].FieldsList = {1, 2};
Background Field = 3;

Mesh.CharacteristicLengthExtendFromBoundary = 0;
Mesh.CharacteristicLengthFromPoints = 0;
Mesh.CharacteristicLengthFromCurvature = 0;

Physical Surface("bottom", 1) = {2}; 
Physical Surface("top", 2) = {3};    
Physical Surface("side", 3) = {1};   
Physical Volume("fluid", 100) = {1};