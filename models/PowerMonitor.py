import time
import subprocess
import pynvml
import pandas as pd
from tabulate import tabulate


def get_gpu_power():
    """Get GPU power usage using pynvml (NVIDIA GPUs only)."""
    try:
        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)  # First GPU
        power = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000  # Convert mW to W
        pynvml.nvmlShutdown()
        return round(power, 2)
    except Exception as e:
        print(f"Error getting GPU power: {e}")
        return None


def get_system_power():
    """Get total system power usage using powerstat."""
    try:
        output = subprocess.run(["sudo", "-n", "powerstat", "2", "1"], capture_output=True, text=True).stdout
        lines = output.split("\n")
        for line in reversed(lines):  # Reverse to find last valid power reading
            if "Watts" in line:
                try:
                    power_value = float(line.split()[0])
                    return round(power_value, 2)
                except ValueError:
                    continue
    except subprocess.CalledProcessError:
        print("Error: Ensure powerstat is installed and you have sudo privileges.")
    except Exception as e:
        print(f"Error getting system power: {e}")
    return None


def main():
    print("Monitoring power usage (Press Ctrl+C to stop)...\n")
    headers = ["Time (s)", "GPU Power (W)", "System Power (W)"]
    df = pd.DataFrame(columns=headers)
    start_time = time.time()

    try:
        print(tabulate([], headers=headers, tablefmt="grid"))
        while True:
            elapsed_time = round(time.time() - start_time, 2)
            gpu_power = get_gpu_power()
            system_power = get_system_power()

            row = [elapsed_time, gpu_power if gpu_power else 'N/A', system_power if system_power else 'N/A']
            df.loc[len(df)] = row

            print(tabulate([row], tablefmt="grid"))
            time.sleep(1)  # Adjust as needed

    except KeyboardInterrupt:
        print("\nStopping power monitoring...")
        df.to_csv("power_usage_log.csv", index=False)
        print("Data saved to power_usage_log.csv")


if __name__ == "__main__":
    main()
