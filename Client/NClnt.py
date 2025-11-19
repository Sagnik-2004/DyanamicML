import socket
import json
import subprocess
import importlib
import platform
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
ensure_package('scikit-learn')
ensure_package('GPUtil')

import psutil

# Function to collect system information
def get_system_info():
    os_info = {
        'os': platform.system(),
        'os_version': platform.version(),
        'architecture': platform.architecture()[0],
        'machine': platform.machine()
    }

    processor_info = {
        'cpu_name': get_cpu_name(),
    }

    # GPU information
    gpu_info = get_gpu_info()

    # Processor information
    try:
        processor_info['cpu_count'] = psutil.cpu_count(logical=False)
        processor_info['cpu_count_logical'] = psutil.cpu_count(logical=True)
        processor_info['cpu_freq'] = psutil.cpu_freq()._asdict()
    except Exception as e:
        processor_info['cpu_info_error'] = str(e)

    return {
        'os_info': os_info,
        'processor_info': processor_info,
        'gpu_info': gpu_info
    }

def get_cpu_name():
    system = platform.system()
    if system == "Windows":
        return get_cpu_name_windows()
    elif system == "Linux":
        return get_cpu_name_linux()
    elif system == "Darwin":  # macOS
        return get_cpu_name_macos()
    else:
        return "Unsupported operating system"

def get_cpu_name_windows():
    try:
        output = subprocess.check_output("wmic cpu get name", shell=True)
        cpu_name = output.decode().split('\n')[1].strip()
        return cpu_name
    except Exception as e:
        return f"Error retrieving CPU name: {e}"

def get_cpu_name_linux():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu_name = line.split(":")[1].strip()
                    return cpu_name
    except Exception as e:
        return f"Error retrieving CPU name: {e}"

def get_cpu_name_macos():
    try:
        output = subprocess.check_output("sysctl -n machdep.cpu.brand_string", shell=True)
        cpu_name = output.decode().strip()
        return cpu_name
    except Exception as e:
        return f"Error retrieving CPU name: {e}"

def get_gpu_info():
    """Retrieve GPU information."""
    try:
        import GPUtil
        gpus = GPUtil.getGPUs()
        if not gpus:
            return [{'name': 'No GPU detected'}]
        gpu_info = [
            {
                'name': gpu.name,
                'driver_version': gpu.driver,
                'memory_total': gpu.memoryTotal,
                'memory_free': gpu.memoryFree,
                'memory_used': gpu.memoryUsed
            }
            for gpu in gpus
        ]
        return gpu_info
    except Exception as e:
        return [{'error': f"Error retrieving GPU information: {e}"}]

# Function to continuously receive messages from the server
def receive_messages(client_socket):
    try:
        while True:
            server_message = client_socket.recv(1024).decode('utf-8')
            if not server_message:
                break
            print("\n[Server]: " + server_message)
    except:
        print("Disconnected from the server.")
    finally:
        client_socket.close()


def run_model(selected_model):
    """Run the local ML code with the selected model."""
    try:
        # Assuming the ML code is in a file named ml_code.py and the function is runmodel
        # Pass the selected model as an argument
        subprocess.run([sys.executable, 'NLow.py', selected_model])
    except Exception as e:
        print(f"Error executing the ML model: {e}")    

def client_program():
    client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_address = ('192.168.0.117', 12345)  # Connect to the server running on localhost
    client_socket.connect(server_address)
    
    # Send the client name to the server
    client_name = input("Enter your client name: ")
    client_socket.send(client_name.encode('utf-8'))

    # Collect and send system information to the server
    system_info = get_system_info()
    client_socket.send(json.dumps(system_info).encode('utf-8'))

    try:
        # Receive selected model details from server
        model_response = client_socket.recv(4096).decode('utf-8')
        print(f"Received model selection response: {model_response}")

        # Pass the model to the local ML code
        run_model(model_response)
        
    except Exception as e:
        print(f"Error in client program: {e}")
    finally:
        client_socket.close()   
    
if __name__ == "__main__":
    client_program()