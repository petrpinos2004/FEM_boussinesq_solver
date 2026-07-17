import gmshMesh_class as g
import numpy as np
import matplotlib.pyplot as plt

plot_special=True

#Simulation parameters
Ra = 20
Pr = 1

time_step=0.1
time_steps=10


test_load = g.gmshMesh('cylinder.msh', 3)
print('Ok')

test_load.inspect_mesh()
print('---------------------------------------')

test_load.calculate_volumes()
print(f'Volumes: {len(test_load.element_volumes)}')

test_load.calculate_shape_functions()
print(f'gradients: {len(test_load.element_gradients)}')

print('---------------------------------------')
# Build FEM system


num_dofs = len(test_load.nodes)
N = num_dofs

#Initialize global matrices
M_global = np.zeros((5*N, 5*N))
E_global = np.zeros((5*N, 5*N))  
p_global = np.zeros(5*N)                         

#Simulation initial conditions
u_x = np.zeros((time_steps, N))
u_y = np.zeros((time_steps, N))
u_z = np.zeros((time_steps, N))

theta = np.zeros((time_steps, N))
p = np.zeros((time_steps, N))

#Iterate through ALL elements
for element_id, element_data in test_load.elements.items():
    element_type, tags, element_nodes = element_data
    
    # Only process 3D elements (tetrahedra)
    if element_type != test_load.element_types['tetrahedron']:
        continue

    volume = test_load.element_volumes[element_id]
    gradients = test_load.element_gradients[element_id]  # List of 4 gradients (one per node)
    
    # Compute centroid for quadrature
    vertices_coords = np.array([test_load.nodes[node] for node in element_nodes])
    centroid = np.mean(vertices_coords, axis=0)
    
    # Get shape functions at centroid
    shape_funcs = test_load.get_shape_functions_at_point(element_id, centroid[0], centroid[1], centroid[2])
    
    n_nodes = len(element_nodes)
    
    #Build LOCAL continuity matrix
    m_local = np.zeros((5*n_nodes, 5*n_nodes))
    for i in range(n_nodes):
        row = 5*i + 3
        Ni = shape_funcs[i]
        for j in range(n_nodes):        
            grad_j = np.array(gradients[j][:3])
            val = Ni * grad_j * volume  # vector     
            m_local[row, 5*j + 0] += val[0]  # u
            m_local[row, 5*j + 1] += val[1]  # v
            m_local[row, 5*j + 2] += val[2]  # w

        if plot_special:
            if element_id==4659:
                if i==3:
                    g.gmshMesh.check_plot(m_local, 'Continuity_matrix_visual_test')

    
    #Build LOCAL energy
    n=0
    E_local = np.zeros((5*n_nodes, 5*n_nodes))
    E_local_RHS = np.zeros((5*n_nodes))
    for i in range(n_nodes):
        row = 5*i + 4
        Ni = shape_funcs[i]
        grad_i = np.array(gradients[i][:3])
        for j in range(n_nodes):
            col = 5*j + 4
            grad_j = np.array(gradients[j][:3])
            u_vec = np.array([u_x[n, element_nodes[j] - 1], u_y[n, element_nodes[j] - 1], u_z[n, element_nodes[j] - 1]])   
            val = 1/np.sqrt(Ra*Pr) * np.dot(grad_i, grad_j) * volume
            val2 = Ni * np.dot(u_vec, grad_j) * volume 
            val_BDF = 1/time_step * ((volume / 10.0) if i == j else (volume / 20.0)) #only two possible outcomes
            E_local[row, col] += val + val2 + val_BDF
            E_local_RHS[row] += val_BDF*theta[n, element_nodes[j] - 1]

        if plot_special:
            if element_id==4659:
                if i==3:
                    g.gmshMesh.check_plot(E_local, 'Energy_matrix_visual_test')
                    g.gmshMesh.check_plot(E_local_RHS, 'Energy_RHS_vector_visual_test')


    # Build LOCAL momentum matrix   
    p_local = np.zeros((5*n_nodes, 5*n_nodes, 3))
    p_local_RHS = np.zeros((5*n_nodes, 3))
    for x in range(3):
        for i in range(n_nodes):
            row = 5*i + x
            Ni = shape_funcs[i]
            grad_i = np.array(gradients[i][:3])
            for j in range(n_nodes):
                Nj = shape_funcs[j]
                grad_j = np.array(gradients[j][:3])
                u_vec = np.array([u_x[n, element_nodes[j] - 1], u_y[n, element_nodes[j] - 1], u_z[n, element_nodes[j] - 1]])   
                val = np.sqrt(Pr/Ra) * np.dot(grad_i,grad_j) * volume
                val2 = Ni * np.dot(u_vec, grad_j) * volume  
                val3 = Ni * grad_j[x] * volume
                if x==2:
                    val4 = -(volume / 10.0) if i == j else -(volume / 20.0)
                else:
                    val4 = 0
                val_BDF = 1/time_step * ((volume / 10.0) if i == j else (volume / 20.0))
                
                p_local[row, 5*j + x, x] += val + val2 + val_BDF
                p_local[row, 5*j + 3, x] += val3
                p_local[row, 5*j + 4, x] += val4
                p_local_RHS[row, x] += val_BDF*u_vec[x]

            if plot_special:
                if element_id==4659:
                    if i==3:
                        g.gmshMesh.check_plot(p_local[:, :, x], f'Momentum_{x}_component_matrix_visual_test')
                        g.gmshMesh.check_plot(p_local_RHS[:, x], f'Momentum_{x}_component_RHS_vector_visual_test')


    RESULTING_LOCAL_STIFFNESS_MATRIX = m_local + E_local + p_local[:, :, 0] + p_local[:, :, 1] + p_local[:, :, 2] 
    RESULTING_LOCAL_RHS_VECTOR = E_local_RHS + p_local_RHS[:, 0] + p_local_RHS[:, 1] + p_local_RHS[:, 2]
    
    # 6. ASSEMBLE into global matrices (this is the key step)
    #for i in range(n_nodes):
     #   global_i = element_nodes[i] - 1  # Convert to 0-indexed
        
      #  for j in range(n_nodes):
       #     global_j = element_nodes[j] - 1
            
        #    K_global[global_i, global_j] += K_local[i, j]
         #   M_global[global_i, global_j] += M_local[i, j]

#print(f"Global stiffness matrix shape: {K_global.shape}")
#print(f"Global mass matrix shape: {M_global.shape}")

#np.set_printoptions(precision=2, suppress=True, linewidth=200)


