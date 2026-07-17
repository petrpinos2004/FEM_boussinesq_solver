
#
# gmshMesh_class.py 
#
# ver 1.32
#
#
# for GMSH version 2 ASCII meshes




import numpy as np
import matplotlib.pyplot as plt
from math import factorial
from ast import literal_eval
from scipy import sparse

from tqdm import tqdm


class gmshMesh:

    element_types = {"point": 15, "line": 1, "triangle": 2, "tetrahedron" : 4  }
    invelement_types = {15 : "point", 1 : "line", 2 : "triangle", 4 : "tetrahedron"  }
    dimensionelements = {0 : "point", 1 : "line", 2 : "triangle", 3 : "tetrahedron"}

    def __init__(self, filename, dimension):
        self.filename = filename
        self.mesh_dimension = dimension

        self.numnodes = None ; self.nodes = {}
        self.numelements = None ; self.elements = {}
        self.numphysical = None ; self.physical = {} ; self.physical_hash = {}
        
        self.numelements_types = {}
        self.boundary_nodes = {}
    
        self.element_volumes = {}
        self.element_gradients = {}
        self.element_tags = {}



        self._mesh_parse()


    def _mesh_parse(self):
        with open(self.filename, 'r') as file:
            lines = file.readlines()

        current_section = None
        read_number = False
        
        for line in lines:
            line = line.strip()
            if line.startswith('$'):
                current_section = line[1:]  # strip leading '$'
                read_number = True
                continue  # Skip section header

            if current_section == 'PhysicalNames':
              if read_number==True:
                self.numphysical = int(line)
                read_number = False
              elif line != '$EndPhysicalNames':
                self._parse_physical(line)

            if current_section == 'Nodes':
              if read_number==True:
                self.numnodes = int(line)
                read_number = False
              elif line != '$EndNodes':
                self._parse_node(line)
                
            elif current_section == 'ParametricNodes':
              if read_number==True:
                self.numnodes = int(line)
                read_number = False
              elif line != '$EndParametricNodes':
                self._parse_parametric_node(line)
                
            elif current_section == 'Elements':
              if read_number==True:
                self.numelements = int(line)
                read_number = False
              elif line != '$EndElements':
                self._parse_element(line)

        self._parse_element_types()


    def _parse_physical(self, line):
        parts = line.split()
        type_dim = int(parts[0])
        type_label = int(parts[1]) 
        type_name = parts[2].strip('"')
        self.physical[type_name] = {
            "dim": type_dim,
            "label": type_label,
            "nodes": []
        }
        self.physical_hash[type_label] = type_name

    def _parse_node(self, line):
        parts = line.split()
        node_id = int(parts[0])
        coordinates = list(map(float, parts[1:])) 
        self.nodes[node_id] = coordinates

    def _parse_parametric_node(self, line):
        parts = line.split()
        node_id = int(parts[0])
        # Parametric nodes format: node_id x y z parametric_u parametric_v
        # We only need the x,y,z coordinates
        coordinates = list(map(float, parts[1:4])) 
        self.nodes[node_id] = coordinates

    def _parse_element(self, line):
        parts = line.split()
        element_id = int(parts[0])
        element_type = int(parts[1]) 
        num_tags = int(parts[2])
        element_tags = list(map(int, parts[3:3+num_tags]  ))
        connectivity = list(map(int, parts[3+num_tags:])) 
        self.elements[element_id] = (element_type, element_tags, connectivity)

        



    def _parse_element_types(self):
      found_types = []
      for _,(element_type,_,_) in self.elements.items():
        if element_type not in found_types:
          found_types.append(element_type)

      for individual in found_types:
        count = 0
        for elid,eldata in self.elements.items():
           if eldata[0] == individual:
               count += 1

        inv_individual = self.invelement_types[individual]
        self.numelements_types[inv_individual] = count




# ----------------------------------------------------------




    def inspect_mesh(self):
        print(f"mesh file: {self.filename}")
        print(f"   dimension: {self.mesh_dimension}")
        if self.numnodes is not None:
           actual_nodes = len(self.nodes)
           print(f"   num nodes: {self.numnodes} (actual: {actual_nodes})")
           if actual_nodes != self.numnodes:
               print(f"   WARNING: Node count mismatch! Expected {self.numnodes}, got {actual_nodes}")
        if self.numelements is not None:
          print(f"   num elements: {self.numelements}")
          if self.numelements_types is not None:
             for inv_individual in self.numelements_types:
                print(f"      {inv_individual}: {self.numelements_types[inv_individual]}")
        if self.numphysical is not None:
          print(f"   physical: {list(self.physical.keys())}")

        print()

    def inspect_node(self, node_id):
        print(f"node id: {node_id}")
        coords = self.nodes[node_id]
        print(f"   coords: {coords}")
        print()

    def inspect_element(self, element_id,check=False):
        print(f"element id: {element_id}")
        current_element = self. elements[element_id]
        print(f"   type: {self.invelement_types[current_element[0]]}")
        print(f"   tags: {current_element[1]}")
        print(f"   nodes: {current_element[2]}")

        if element_id in self.element_volumes:
           print(f"   volume: {self.element_volumes[element_id]}")
        if element_id in self.element_gradients:
           print(f"   gradients: {self.element_gradients[element_id]}")

           print()
           
           # check the shape functions over on element
           if check == True:
             eldata = self.elements[element_id]
             element_nodes = eldata[2]
             gradients = self.element_gradients[element_id]

             for l in range(len(element_nodes)):
                test = []
                gradient = gradients[l]
                for k in range(len(element_nodes)):
                    node = self.nodes[element_nodes[k]]
                    test.append(node[0]*gradient[0]+node[1]*gradient[1]+node[2]*gradient[2]+gradient[3])

                print(f"   {test}")

        print()




# ------------------------------------------------------




    def simplex_volume(self, vertices, signed=False, column=None):
       num_vertices = len(vertices)
       dimension = num_vertices-1

       matrix = []
       for v in vertices:
          coords = self.nodes[v]  
          row = list(coords[:dimension]) + [1]  
          matrix.append(row)

       matrix = np.array(matrix)

       if column is not None:
         matrix[0,column] = 1.0
         matrix[1:,column] = 0.0
         signed = True

       determinant = np.linalg.det(matrix)
    
       if not signed:
          return abs(determinant) / factorial(dimension)
       else:
          return determinant




    def calculate_volumes(self,seek='default'):
       if seek == 'default':
         seek = self.dimensionelements[self.mesh_dimension]
       for element_id,eldata in tqdm(self.elements.items(),desc='calculating volumes',total=self.numelements):
          if eldata[0] ==  self.element_types[seek]:
             vertices = eldata[2]
             # Check if all vertices exist in nodes
             for v in vertices:
                 if v not in self.nodes:
                     print(f"ERROR: Element {element_id} references non-existent node {v}")
                     if self.nodes:
                         print(f"Available nodes: {min(self.nodes.keys())} to {max(self.nodes.keys())}")
                     else:
                         print("ERROR: No nodes loaded at all!")
                     raise KeyError(f"Node {v} not found in mesh. Element {element_id} has invalid connectivity.")
             volume = self.simplex_volume(vertices)
             self.element_volumes[element_id] = volume



    def calculate_shape_functions(self,seek='default'):
       if seek == 'default':
         seek = self.dimensionelements[self.mesh_dimension]
       for element_id,eldata in tqdm(self.elements.items(),desc='calculating shape functions',total=self.numelements):
          if eldata[0] ==  self.element_types[seek]:
             gradients = []
             vertices = eldata[2]
             rolled_vertices = vertices.copy()
             for node in range(len(vertices)):
                  gradient = []

                  now_volume = self.simplex_volume(rolled_vertices, signed=True)
                  for col in range(len(vertices)):
                     now_minor = self.simplex_volume(rolled_vertices, signed=True,column=col)
                     gradient.append(now_minor/now_volume)

                  gradients.append(gradient)
                  rolled_vertices = np.roll(rolled_vertices,-1)

             self.element_gradients[element_id] = gradients



    def get_shape_functions_at_point(self, element_id, x, y, z):
      if element_id not in self.element_gradients:
          raise ValueError(f"Gradients not calculated for element {element_id}")
      gradients = self.element_gradients[element_id]
      shape_funcs = []
      for i in range(len(gradients)):
          if self.mesh_dimension == 2:
              N_i = gradients[i][0] * x + gradients[i][1] * y + gradients[i][2]
          elif self.mesh_dimension == 3:
              N_i = gradients[i][0] * x + gradients[i][1] * y + gradients[i][2] * z + gradients[i][3]
          else:
              raise ValueError(f"Unsupported mesh dimension: {self.mesh_dimension}")
          shape_funcs.append(N_i)
      return shape_funcs


    #############PLOT RESULTS OF SIMULATIONS#############
    @staticmethod
    def plot_temperature_slice(step_idx, time_step, mesh, theta_data):
        
        coords = np.array(list(mesh.nodes.values()))
        T = theta_data[step_idx]
        
        #Slice through the center (Y-axis = 0)
        mask = np.abs(coords[:, 1]) < 0.1 
        
        if np.sum(mask) < 3:
            print("Warning: Not enough nodes in slice. Increase the mask tolerance.")
            return

        slice_X = coords[mask, 0]
        slice_Z = coords[mask, 2] 
        slice_T = T[mask]

        plt.figure(figsize=(10, 8)) 
        
        #Correspond to -0.5, 0.5 BCs
        levels = np.linspace(-0.5, 0.5, 21)
        
        #plot tempearature field
        cntr = plt.tricontourf(slice_X, slice_Z, slice_T, 
                            levels=levels, cmap='RdYlBu_r')
        plt.colorbar(cntr, label='Nondimensional Temperature (theta)')
        
        plt.title(f"Vertical Temperature Slice\nTime {step_idx * time_step}")
        plt.xlabel("Radius (scaled)")
        plt.ylabel("Cylinder Height (scaled)")
        
        plt.xlim(-0.5, 0.5)
        plt.ylim(0, 1.0)
        
        plt.gca().set_aspect('equal', adjustable='box') 
        
        plt.savefig(f"Ra1e6/ostra/temp_slice_{step_idx:03d}.png", dpi=150)
        plt.close()



    @staticmethod
    def plot_convection_2d(step_idx, time_step, mesh, theta_data, u_x, u_y, u_z):
    
        coords = np.array(list(mesh.nodes.values()))
        
        #Slice through the center (Y-axis = 0)
        mask = np.abs(coords[:, 1]) < 0.05 

        x_slice = coords[mask, 0]
        z_slice = coords[mask, 2]
        ux_slice = u_x[step_idx, mask]
        uy_slice = u_x[step_idx, mask]
        uz_slice = u_z[step_idx, mask]

        magnitude = np.sqrt(ux_slice**2 + uy_slice**2 + uz_slice**2)

        plt.figure(figsize=(10, 8))
        
        #Plot velocity magnitude
        cntr = plt.tricontourf(x_slice, z_slice, magnitude, 
                            levels=np.linspace(0, 1, 21), cmap='turbo')
        plt.colorbar(cntr, label='Non-dimensional Velocity magnitude')

        #Plot velocity vector field
        plt.quiver(x_slice, z_slice, ux_slice, uz_slice, 
                   color='black', alpha=0.6, scale=0.5)

        plt.title(f"Convection Plume & Velocity Field\nTime {step_idx * time_step}")
        plt.xlabel("Radius (scaled)")
        plt.ylabel("Height (scaled)")
        plt.gca().set_aspect('equal')
        plt.savefig(f"Ra1e6/ostra/convection_2d_{step_idx:03d}.png")
        plt.close()


    ########BONUS PLOTS USED FOR VISUALIZATION OF SYSTEM MATRIX#########
    @staticmethod
    def check_plot(tensor, name):
        import numpy as np
        import matplotlib.pyplot as plt

        tensor = np.asarray(tensor)

        labels = [
            'u1','v1','w1','p1','T1',
            'u2','v2','w2','p2','T2',
            'u3','v3','w3','p3','T3',
            'u4','v4','w4','p4','T4'
        ]

        plt.figure(figsize=(10, 8))

        # --- CASE 1: matrix (heatmap) ---
        if tensor.ndim == 2:
            plt.imshow(tensor, aspect='auto', origin='upper')
            plt.colorbar()

            nrows, ncols = tensor.shape
            step = 5

            for k in range(0, nrows, step):
                plt.axhline(k - 0.5, color='white', linewidth=1.5, alpha=0.5)
            for k in range(0, ncols, step):
                plt.axvline(k - 0.5, color='white', linewidth=1.5, alpha=0.5)

            if ncols <= len(labels):
                ticks = list(range(ncols))
                plt.xticks(ticks, labels[:ncols], fontsize=8)
            else:
                ticks = list(range(0, ncols, max(1, ncols // 20)))
                plt.xticks(ticks, [str(t) for t in ticks], fontsize=6)

            if nrows <= len(labels):
                ticks = list(range(nrows))
                plt.yticks(ticks, labels[:nrows], fontsize=8)
            else:
                ticks = list(range(0, nrows, max(1, nrows // 20)))
                plt.yticks(ticks, [str(t) for t in ticks], fontsize=6)

        # --- CASE 2: vector (line plot) ---
        elif tensor.ndim == 1:
            tensor_col = tensor.reshape(-1, 1)

            plt.imshow(tensor_col, aspect='auto', origin='upper')
            plt.colorbar()

            if len(tensor) <= len(labels):
                y = np.arange(len(tensor))
                plt.yticks(y, labels[:len(tensor)], fontsize=8)
            else:
                ticks = list(range(0, len(tensor), max(1, len(tensor) // 20)))
                plt.yticks(ticks, [str(t) for t in ticks], fontsize=6)

            plt.xticks([0], ['value'], fontsize=8)
            for k in range(0, len(tensor), 1):
                plt.axhline(k - 0.5, color='white', linewidth=0.8, alpha=0.3)

        plt.title(f'{name}')
        plt.savefig(f'{name}.png', dpi=300)
        plt.show()


    @staticmethod
    def check_global(matrix, name):
    
      is_sparse = sparse.issparse(matrix)
      if is_sparse:
          # Keep sparse matrices as-is so plt.spy can handle them.
          sparse_matrix = matrix
      else:
          matrix = np.asarray(matrix)
          sparse_matrix = None

      plt.figure(figsize=(10, 10))

      if is_sparse or (hasattr(matrix, 'ndim') and matrix.ndim == 2):
          data = sparse_matrix if is_sparse else matrix
          plt.spy(data, markersize=0.5, color='darkblue', aspect='equal')
          size = data.shape[0]
          step = 5 if size < 500 else 50

          for k in range(0, size, step):
              plt.axhline(k - 0.5, color='gray', linewidth=0.5, alpha=0.2)
              plt.axvline(k - 0.5, color='gray', linewidth=0.5, alpha=0.2)

          plt.title(f"Global Structure: {name}\nSize: {size}x{size}")
          plt.xlabel("Global DOF Index")
          plt.ylabel("Global DOF Index")

      elif matrix.ndim == 1:
          matrix_col = matrix.reshape(-1, 1)
          plt.imshow(matrix_col, aspect='auto', origin='upper', cmap='viridis')
          plt.colorbar(label='Value')

          size = matrix.shape[0]
          step = max(1, size // 20)
          ticks = list(range(0, size, step))
          plt.yticks(ticks, [str(t) for t in ticks], fontsize=6)
          plt.xticks([0], ['value'], fontsize=8)

          plt.title(f"Global Vector: {name}\nSize: {size}")
          plt.xlabel("Value")
          plt.ylabel("Global DOF Index")

      else:
          ndim = matrix.ndim if not is_sparse else matrix.ndim
          raise ValueError(f"check_global only supports 1D or 2D arrays, got ndim={ndim}")

      plt.savefig(f'{name}_global.png', dpi=300)
      plt.show()









