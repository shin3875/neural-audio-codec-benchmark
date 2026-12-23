"""CPU Package power from LibreHardwareMonitor on Windows."""
from contextlib import contextmanager
import ctypes
import math
from statistics import mean, stdev
import subprocess
import time


def priority():
    kernel = ctypes.windll.kernel32
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetPriorityClass.argtypes = (ctypes.c_void_p, ctypes.c_uint32)
    if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x80):
        raise OSError("Set the benchmark process to high priority")


def check_power():
    status = (ctypes.c_ubyte * 12)()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(status) or status[0] != 1:
        raise RuntimeError("Connect AC power before measurement")
    if "381b4222-f694-41f0-9685-ff5bb260df2e" not in subprocess.check_output(
            ["powercfg", "/getactivescheme"], text=True, errors="replace").lower():
        raise RuntimeError("Select the Balanced power plan")


def boot_time():
    command = "(Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToUniversalTime().ToString('o')"
    return subprocess.check_output(["powershell.exe", "-NoProfile", "-Command", command], text=True).strip()


class Meter:
    def __init__(self, computer, power_type):
        self.computer = computer
        self.power_type = power_type
        self.pre = 0.0

    def update(self):
        # The power sensor averages over consecutive updates. Timestamp each midpoint.
        start = time.perf_counter()
        for hw in self.computer.Hardware:
            hw.Update()
            for child in hw.SubHardware:
                child.Update()
        return (start + time.perf_counter()) / 2

    def watts(self):
        sensors = (s for hw in self.computer.Hardware for s in hw.Sensors
                   if s.Name == "CPU Package" and s.SensorType == self.power_type)
        value = float(next((s.Value for s in sensors), None) or 0)
        if not math.isfinite(value) or value <= 0:
            raise RuntimeError("Check the CPU Package sensor")
        return value

    def idle(self, seconds):
        self.update()
        time.sleep(seconds)
        self.update()
        return self.watts()

    def measure_baseline(self, seconds=180):
        count = max(1, int(seconds / 5))
        self.samples = [self.idle(seconds / count) for _ in range(count)]
        self.pre = mean(self.samples)
        self.sd = stdev(self.samples) if count > 1 else 0.0
        return self.pre

    def start(self):
        self.t0 = self.update()

    def stop(self):
        elapsed = self.update() - self.t0
        watts = self.watts()
        return dict(duration_sec=round(elapsed, 3), total_energy_joules=round(watts * elapsed, 4),
                    net_energy_joules_raw=round((watts - self.pre) * elapsed, 4))

    def idle_verification(self, seconds=5):
        post = self.idle(seconds)
        return dict(post_idle_watts=round(post, 3), drift_percent=round(100 * (post - self.pre) / self.pre, 1))


@contextmanager
def open_meter():
    from HardwareMonitor.Hardware import Computer, SensorType

    computer = Computer()
    computer.IsCpuEnabled = computer.IsGpuEnabled = True
    computer.Open()
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        meter = Meter(computer, SensorType.Power)
        meter.update()
        yield meter
    finally:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        computer.Close()
