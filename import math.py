import math

class NonLinearSystemSolver:
    """
    Solver untuk sistem persamaan non-linear:
    f1(x, y) = x² + xy - 10 = 0
    f2(x, y) = y + 3xy² - 57 = 0
    """
    
    def __init__(self, x0, y0, epsilon=0.000001):
        self.x0 = x0
        self.y0 = y0
        self.epsilon = epsilon
        self.max_iter = 1000
        
    def f1(self, x, y):
        """f1(x, y) = x² + xy - 10"""
        return x**2 + x*y - 10
    
    def f2(self, x, y):
        """f2(x, y) = y + 3xy² - 57"""
        return y + 3*x*y**2 - 57
    
    # Fungsi iterasi untuk Metode Titik Tetap (IT)
    def g1A(self, x, y):
        """g1A: x = sqrt(10 - xy)"""
        val = 10 - x*y
        if val < 0:
            return -math.sqrt(abs(val))
        return math.sqrt(val)
    
    def g2A(self, x, y):
        """g2A: y = 57 - 3xy²"""
        return 57 - 3*x*y**2
    
    def g1B(self, x, y):
        """g1B: x = (10 - x²)/y jika y != 0"""
        if abs(y) < 1e-10:
            return x
        return (10 - x**2) / y
    
    def g2B(self, x, y):
        """g2B: y = sqrt((57 - y)/(3x)) jika x != 0"""
        if abs(x) < 1e-10:
            return y
        val = (57 - y) / (3*x)
        if val < 0:
            return -math.sqrt(abs(val))
        return math.sqrt(val)
    
    def jacobi(self, g1_func, g2_func, name):
        """Metode Jacobi"""
        x, y = self.x0, self.y0
        iterations = []
        iterations.append([0, x, y, self.f1(x, y), self.f2(x, y)])
        
        for i in range(1, self.max_iter + 1):
            try:
                x_new = g1_func(x, y)
                y_new = g2_func(x, y)
                
                error = max(abs(x_new - x), abs(y_new - y))
                x, y = x_new, y_new
                
                iterations.append([i, x, y, self.f1(x, y), self.f2(x, y)])
                
                if error < self.epsilon:
                    return {
                        'method': 'Jacobi - ' + name,
                        'converged': True,
                        'iterations': i,
                        'solution': (x, y),
                        'error': error,
                        'history': iterations
                    }
            except:
                return {
                    'method': 'Jacobi - ' + name,
                    'converged': False,
                    'iterations': i,
                    'solution': (x, y),
                    'error': float('inf'),
                    'history': iterations,
                    'note': 'Overflow atau division by zero'
                }
        
        return {
            'method': 'Jacobi - ' + name,
            'converged': False,
            'iterations': self.max_iter,
            'solution': (x, y),
            'error': error,
            'history': iterations
        }
    
    def seidel(self, g1_func, g2_func, name):
        """Metode Gauss-Seidel"""
        x, y = self.x0, self.y0
        iterations = []
        iterations.append([0, x, y, self.f1(x, y), self.f2(x, y)])
        
        for i in range(1, self.max_iter + 1):
            try:
                x_new = g1_func(x, y)
                y_new = g2_func(x_new, y)  # Menggunakan x_new
                
                error = max(abs(x_new - x), abs(y_new - y))
                x, y = x_new, y_new
                
                iterations.append([i, x, y, self.f1(x, y), self.f2(x, y)])
                
                if error < self.epsilon:
                    return {
                        'method': 'Seidel - ' + name,
                        'converged': True,
                        'iterations': i,
                        'solution': (x, y),
                        'error': error,
                        'history': iterations
                    }
            except:
                return {
                    'method': 'Seidel - ' + name,
                    'converged': False,
                    'iterations': i,
                    'solution': (x, y),
                    'error': float('inf'),
                    'history': iterations,
                    'note': 'Overflow atau division by zero'
                }
        
        return {
            'method': 'Seidel - ' + name,
            'converged': False,
            'iterations': self.max_iter,
            'solution': (x, y),
            'error': error,
            'history': iterations
        }
    
    def newton_raphson(self):
        """Metode Newton-Raphson"""
        x, y = self.x0, self.y0
        iterations = []
        iterations.append([0, x, y, self.f1(x, y), self.f2(x, y)])
        
        for i in range(1, self.max_iter + 1):
            # Hitung Jacobian
            df1_dx = 2*x + y
            df1_dy = x
            df2_dx = 3*y**2
            df2_dy = 1 + 6*x*y
            
            # Determinan
            det = df1_dx * df2_dy - df1_dy * df2_dx
            
            if abs(det) < 1e-10:
                return {
                    'method': 'Newton-Raphson',
                    'converged': False,
                    'iterations': i,
                    'solution': (x, y),
                    'error': float('inf'),
                    'history': iterations,
                    'note': 'Singular Jacobian'
                }
            
            # Solve: J * delta = -F menggunakan Cramer's rule
            f1_val = self.f1(x, y)
            f2_val = self.f2(x, y)
            
            delta_x = (-f1_val * df2_dy + f2_val * df1_dy) / det
            delta_y = (f1_val * df2_dx - f2_val * df1_dx) / det
            
            x_new = x + delta_x
            y_new = y + delta_y
            
            error = max(abs(delta_x), abs(delta_y))
            x, y = x_new, y_new
            
            iterations.append([i, x, y, self.f1(x, y), self.f2(x, y)])
            
            if error < self.epsilon:
                return {
                    'method': 'Newton-Raphson',
                    'converged': True,
                    'iterations': i,
                    'solution': (x, y),
                    'error': error,
                    'history': iterations
                }
        
        return {
            'method': 'Newton-Raphson',
            'converged': False,
            'iterations': self.max_iter,
            'solution': (x, y),
            'error': error,
            'history': iterations
        }
    
    def secant(self):
        """Metode Secant"""
        x, y = self.x0, self.y0
        
        # Perlu 2 titik awal
        h = 0.01
        x_prev, y_prev = x - h, y - h
        
        iterations = []
        iterations.append([0, x, y, self.f1(x, y), self.f2(x, y)])
        
        for i in range(1, self.max_iter + 1):
            # Approksimasi Jacobian
            if abs(x - x_prev) > 1e-10:
                df1_dx = (self.f1(x, y) - self.f1(x_prev, y)) / (x - x_prev)
                df2_dx = (self.f2(x, y) - self.f2(x_prev, y)) / (x - x_prev)
            else:
                df1_dx = 0
                df2_dx = 0
            
            if abs(y - y_prev) > 1e-10:
                df1_dy = (self.f1(x, y) - self.f1(x, y_prev)) / (y - y_prev)
                df2_dy = (self.f2(x, y) - self.f2(x, y_prev)) / (y - y_prev)
            else:
                df1_dy = 0
                df2_dy = 0
            
            det = df1_dx * df2_dy - df1_dy * df2_dx
            
            if abs(det) < 1e-10:
                return {
                    'method': 'Secant',
                    'converged': False,
                    'iterations': i,
                    'solution': (x, y),
                    'error': float('inf'),
                    'history': iterations,
                    'note': 'Singular approximation'
                }
            
            f1_val = self.f1(x, y)
            f2_val = self.f2(x, y)
            
            delta_x = (-f1_val * df2_dy + f2_val * df1_dy) / det
            delta_y = (f1_val * df2_dx - f2_val * df1_dx) / det
            
            x_prev, y_prev = x, y
            x_new = x + delta_x
            y_new = y + delta_y
            
            error = max(abs(delta_x), abs(delta_y))
            x, y = x_new, y_new
            
            iterations.append([i, x, y, self.f1(x, y), self.f2(x, y)])
            
            if error < self.epsilon:
                return {
                    'method': 'Secant',
                    'converged': True,
                    'iterations': i,
                    'solution': (x, y),
                    'error': error,
                    'history': iterations
                }
        
        return {
            'method': 'Secant',
            'converged': False,
            'iterations': self.max_iter,
            'solution': (x, y),
            'error': error,
            'history': iterations
        }
    
    def solve_all(self, nim_mod4):
        """Selesaikan dengan metode yang sesuai berdasarkan NIM mod 4"""
        results = []
        
        if nim_mod4 == 0:
            results.append(self.jacobi(self.g1A, self.g2A, "g1A & g2A"))
            results.append(self.seidel(self.g1A, self.g2A, "g1A & g2A"))
            
        elif nim_mod4 == 1:
            results.append(self.jacobi(self.g1A, self.g2B, "g1A & g2B"))
            results.append(self.seidel(self.g1A, self.g2B, "g1A & g2B"))
            
        elif nim_mod4 == 2:
            results.append(self.jacobi(self.g2A, self.g1B, "g2A & g1B"))
            results.append(self.seidel(self.g1B, self.g2A, "g1B & g2A"))
            
        else:  # nim_mod4 == 3
            results.append(self.jacobi(self.g1B, self.g2B, "g1B & g2B"))
            results.append(self.seidel(self.g1B, self.g2B, "g1B & g2B"))
        
        results.append(self.newton_raphson())
        results.append(self.secant())
        
        return results


def print_results(results):
    """Cetak hasil dalam format yang rapi"""
    print("=" * 100)
    print("HASIL PEMECAHAN SISTEM PERSAMAAN NON-LINEAR")
    print("=" * 100)
    print("Sistem Persamaan:")
    print("  f1(x, y) = x² + xy - 10 = 0")
    print("  f2(x, y) = y + 3xy² - 57 = 0")
    print("\nTebakan Awal: x0 = 1.5, y0 = 3.5")
    print("Epsilon (toleransi): 0.000001")
    print("=" * 100)
    
    for i, result in enumerate(results, 1):
        print("\n{0}. METODE: {1}".format(i, result['method']))
        print("-" * 100)
        
        if result['converged']:
            x, y = result['solution']
            print("STATUS: KONVERGEN")
            print("Iterasi: {0}".format(result['iterations']))
            print("Solusi: x = {0:.10f}, y = {1:.10f}".format(x, y))
            print("Error: {0:.2e}".format(result['error']))
            
            solver = NonLinearSystemSolver(1.5, 3.5)
            f1_val = solver.f1(x, y)
            f2_val = solver.f2(x, y)
            print("Verifikasi:")
            print("  f1(x, y) = {0:.2e}".format(f1_val))
            print("  f2(x, y) = {0:.2e}".format(f2_val))
            
            print("\nIterasi Terakhir (5 iterasi):")
            print("{0:<6} {1:<15} {2:<15} {3:<15} {4:<15}".format('Iter', 'x', 'y', 'f1(x,y)', 'f2(x,y)'))
            history = result['history']
            start_idx = max(0, len(history) - 5)
            for iter_data in history[start_idx:]:
                print("{0:<6} {1:<15.10f} {2:<15.10f} {3:<15.2e} {4:<15.2e}".format(
                    iter_data[0], iter_data[1], iter_data[2], iter_data[3], iter_data[4]))
        else:
            print("STATUS: TIDAK KONVERGEN")
            if 'note' in result:
                print("Catatan: {0}".format(result['note']))
        
        print("-" * 100)


# ===== PROGRAM UTAMA =====
if __name__ == "__main__":
    print("SOLVER SISTEM PERSAMAAN NON-LINEAR")
    print("=" * 100)
    
    nim_input = input("Masukkan 2 digit terakhir NIM Anda: ")
    try:
        nim_last2 = int(nim_input)
        nim_mod4 = nim_last2 % 4
        print("NIM mod 4 = {0}".format(nim_mod4))
    except:
        print("Input tidak valid, menggunakan NIM mod 4 = 0")
        nim_mod4 = 0
    
    # Inisialisasi solver
    solver = NonLinearSystemSolver(x0=1.5, y0=3.5, epsilon=0.000001)
    
    # Selesaikan dengan semua metode
    results = solver.solve_all(nim_mod4)
    
    # Tampilkan hasil
    print_results(results)
    
    # Simpan hasil ke file
    output_file = "hasil_nim_mod_{0}.txt".format(nim_mod4)
    with open(output_file, 'w') as f:
        f.write("=" * 100 + "\n")
        f.write("HASIL PEMECAHAN SISTEM PERSAMAAN NON-LINEAR\n")
        f.write("=" * 100 + "\n")
        f.write("NIM mod 4: {0}\n".format(nim_mod4))
        f.write("Tebakan Awal: x0 = 1.5, y0 = 3.5\n")
        f.write("Epsilon: 0.000001\n\n")
        
        for i, result in enumerate(results, 1):
            f.write("\n{0}. METODE: {1}\n".format(i, result['method']))
            f.write("-" * 100 + "\n")
            
            if result['converged']:
                x, y = result['solution']
                f.write("STATUS: KONVERGEN\n")
                f.write("Iterasi: {0}\n".format(result['iterations']))
                f.write("Solusi: x = {0:.10f}, y = {1:.10f}\n".format(x, y))
                f.write("Error: {0:.2e}\n\n".format(result['error']))
                
                f.write("{0:<6} {1:<20} {2:<20} {3:<20} {4:<20}\n".format(
                    'Iter', 'x', 'y', 'f1(x,y)', 'f2(x,y)'))
                for iter_data in result['history']:
                    f.write("{0:<6} {1:<20.12f} {2:<20.12f} {3:<20.2e} {4:<20.2e}\n".format(
                        iter_data[0], iter_data[1], iter_data[2], iter_data[3], iter_data[4]))
            else:
                f.write("STATUS: TIDAK KONVERGEN\n")
                if 'note' in result:
                    f.write("Catatan: {0}\n".format(result['note']))
            
            f.write("-" * 100 + "\n")
    
    print("\nHasil disimpan ke: {0}".format(output_file))
    print("\nSelesai!")
    input("\nTekan Enter untuk keluar...")