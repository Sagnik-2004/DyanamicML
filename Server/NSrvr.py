import socket
import threading
import json
import subprocess
import importlib
import cpuinfo
import sys

# Function to install and ensure packages are installed
def install_package(package):
    """Install the given package using pip."""    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", package])
    except subprocess.CalledProcessError as e:
        print(f"Failed to install package {package}: {e}")

def ensure_package(package_name):
    """Check if a package is installed, and install it if not."""    
    try:
        importlib.import_module(package_name)
    except ImportError:
        print(f"Package {package_name} not found. Installing...")
        install_package(package_name)

# Ensure necessary packages are installed
ensure_package('psutil')
ensure_package('Py-cpuinfo')
# Ensure GPUtil is installed if used
# ensure_package('GPUtil')

# Mapping of GPU names to FLOPs
gpu_flops_mapping = {
    "Tesla T4": 8.1e12,
    "NVIDIA GeForce GTX 1650": 5.0e12,
    "NVIDIA GeForce GTX 1650 Ti": 5.0e12,
    "NVIDIA GeForce GTX 1050": 2.1e12,
    "NVIDIA GeForce GTX 1050 Ti": 2.4e12,
    "NVIDIA GeForce RTX 2050": 7.8e12,
    "NVIDIA GeForce RTX 2050 Ti": 7.8e12,
    "NVIDIA GeForce RTX 3050": 9.0e12,
    "NVIDIA GeForce RTX 4070": 35.6e12,
    "NVIDIA GeForce RTX 4070 Ti": 40.0e12,
    "NVIDIA GeForce RTX 4080": 49.0e12
}

# Model repository with FLOPs, accuracy, file name, and time required
model_flops_repository = {
    "1": {"flops": 82020, "accuracy": 0.976608, "time_required": "01:11"},  # Model A code
    #"model_B": {"flops": 1.1e9, "accuracy": 0.85, "file": "model_B.py", "time_required": "00:05"},  # Model B code
    #"model_C": {"flops": 3.2e9, "accuracy": 0.92, "file": "model_C.py", "time_required": "00:20"},  # Model C code
    #"model_D": {"flops": 7.5e9, "accuracy": 0.95, "file": "model_D.py", "time_required": "00:30"},  # Model D code
}


# Utility function to convert time from MM:SS to seconds
def time_to_seconds(time_str):
    """Convert MM:SS format time string to total seconds."""    
    try:
        minutes, seconds = map(int, time_str.split(':'))
        return minutes * 60 + seconds
    except ValueError:
        print(f"Invalid time format: {time_str}")
        return 0

# Function to calculate GPU FLOPs based on the GPU name
def calculate_gpu_flops(gpu_info):
    if 'error' in gpu_info[0]:
        return 0
    gpu_flops = 0
    for gpu in gpu_info:
        gpu_name = gpu.get('name', 'Unknown GPU')
        gpu_flops += gpu_flops_mapping.get(gpu_name, 0)
    return gpu_flops

# Function to calculate CPU FLOPs based on logical cores
def calculate_cpu_flops_logical(processor_info):
    flops_per_cycle = get_avx_version()
    cpu_cores = processor_info.get('cpu_count_logical', 1)
    cpu_frequency = processor_info['cpu_freq']['max'] / 1000  # MHz to GHz
    cpu_flops_log = cpu_cores * cpu_frequency * flops_per_cycle * 1e9  # FLOPs per second
    return cpu_flops_log


# Function to get AVX version (FLOPs per cycle)
def get_avx_version():
    try:
        info = cpuinfo.get_cpu_info()
        flags = info['flags']
        
        if 'avx512' in flags:
            return 32
        elif 'avx2' in flags:
            return 16
        elif 'avx' in flags:
            return 8
        elif 'sse' in flags:
            return 4
        else:
            return 1  # Fallback if no AVX or SSE instructions
    except Exception as e:
        return 1

# Function to select the best model based on FLOPs and time
def select_model_based_on_flops_and_time(available_flops, model_flops_repository):
    best_model = None
    best_efficiency = 0

    for model_name, model_info in model_flops_repository.items():
        model_flops = model_info['flops']
        time_required_seconds = time_to_seconds(model_info['time_required'])
        
        if time_required_seconds > 0:
            model_flops_per_second = model_flops / time_required_seconds

            if model_flops <= available_flops:
                if best_model is None or model_flops_per_second > best_efficiency:
                    best_efficiency = model_flops_per_second
                    best_model = model_name
    
    if best_model:
        return best_model
    return "No suitable model found"

# Store client connections and their names
clients = {}
   
def handle_client(client_socket, client_address):
    # Receive the client name
    client_name = client_socket.recv(1024).decode('utf-8')
    clients[client_name] = client_socket
    print(f"{client_name} connected from {client_address}")
    try:
        
        system_info = json.loads(client_socket.recv(4096).decode('utf-8'))
        print(f"System information received: {system_info}")
        
        cpu_flops_logical = calculate_cpu_flops_logical(system_info['processor_info'])
        gpu_flops = calculate_gpu_flops(system_info['gpu_info'])
        
        available_flops = cpu_flops_logical #+ gpu_flops
        
        print(f"Total available FLOPs: {available_flops}")
        
        selected_model = select_model_based_on_flops_and_time(available_flops, model_flops_repository)
        
        print("Selected Model Parameter : ",selected_model)
        
        # Send only the selected model name to the client
        client_socket.send(selected_model.encode('utf-8'))

    except Exception as e:
        print(f"Error during client communication: {e}")
    finally:
        client_socket.close()

def server_program():
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.bind(('0.0.0.0', 12345))
    server_socket.listen(5)
    print("Server is listening for connections...")
    
    while True:
        client_socket, client_address = server_socket.accept()
        client_handler = threading.Thread(target=handle_client, args=(client_socket, client_address))
        client_handler.start()

if __name__ == '__main__':
    server_program()