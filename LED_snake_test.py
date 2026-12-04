#!/usr/bin/env python3
"""WS2812B test for one 16x16 panel on a Raspberry Pi 4, using /dev/spidev0.0.

Python standard library only. Installs nothing, edits no files, and changes no
boot or clock settings. SPI must already be on (dtparam=spi=on).

  python3 ws2812_pi4_test.py check   read-only diagnostics (sends only zeros)
  python3 ws2812_pi4_test.py level   hold the data line HIGH for a multimeter
  python3 ws2812_pi4_test.py         light the first 8 LEDs (same as "test")
  python3 ws2812_pi4_test.py fill    fill all 256 LEDs red, one at a time
  python3 ws2812_pi4_test.py clear   turn every LED off

Ctrl+C stops any mode and clears the panel. Add sudo if you get
"Permission denied" and your account isn't in the spi group.

Wiring (as in the schematic; the Pi 4 header pinout is the same):
  Pi pin 19 (GPIO10, SPI0 MOSI) -> HCT125 pin 2 (1A)
  HCT125 pin 3 (1Y) -> 330-470 ohm -> panel DIN (green wire, INPUT end)
  Pi pin 6 (GND) -> common ground with PSU, HCT125 and panel

Encoding: each WS2812 bit becomes 3 SPI bits at 2.4 MHz (0 -> 100, 1 -> 110),
so one LED takes 9 SPI bytes.

Why "tuning": on a Pi 4 the SPI clock is divided down from the VideoCore
core clock, which the firmware can change with load. Without config.txt
changes (not allowed on this shared Pi), the real SPI rate can differ from
what was requested. Too slow makes every bit read as 1 (white, more current
than a 2 A limit can supply); too fast makes every bit read as 0 (dark).
This script times real transfers to measure the actual bit rate and adjusts
the requested speed until it lands near 2.4 MHz. A low-priority helper
process keeps one CPU core busy while it runs so the clock stays put
(--no-busy turns that off; it stops when the script exits).
"""

import argparse
import array
import fcntl
import itertools
import os
import shutil
import signal
import subprocess
import sys
import time

DEVICE = '/dev/spidev0.0'
LED_COUNT = 256
TARGET_HZ = 2_400_000
TOLERANCE = 0.06        # accept a measured rate within 6% of 2.4 MHz
RESET_BYTES = 150       # 150 bytes * 8 / 2.4 MHz = 500 us of low (latch)
MAX_BRIGHTNESS = 64     # keeps a full panel of one colour well under 2 A
MIN_HZ, MAX_HZ = 500_000, 20_000_000

# spidev ioctls from linux/spi/spidev.h: _IOC(direction, 'k', number, size)
IOC_WRITE, IOC_READ = 1, 2
NR_BITS_PER_WORD, NR_MAX_SPEED_HZ, NR_MODE32 = 3, 4, 5


def ioc(direction, number, size):
    return (direction << 30) | (size << 16) | (ord('k') << 8) | number


# ---------------------------------------------------------------- encoding

def encode_byte(value):
    bits = 0
    for i in range(7, -1, -1):
        bits = (bits << 3) | (0b110 if (value >> i) & 1 else 0b100)
    return bits.to_bytes(3, 'big')


ENCODED = [encode_byte(v) for v in range(256)]
CHANNEL = {'R': 0, 'G': 1, 'B': 2}


def build_frame(pixels, order):
    """pixels: list of (r, g, b). Returns reset + LED data + reset."""
    out = bytearray(RESET_BYTES)
    picks = [CHANNEL[c] for c in order]
    for rgb in pixels:
        for i in picks:
            out += ENCODED[rgb[i]]
    out += bytes(RESET_BYTES)
    return bytes(out)


# --------------------------------------------------------------------- SPI

def read_bufsiz():
    try:
        with open('/sys/module/spidev/parameters/bufsiz') as f:
            return int(f.read().strip())
    except (OSError, ValueError):
        return 4096


class Spi:
    """Opens spidev, sets mode 0 / 8 bits / speed, restores old values on close."""

    PARAMS = ((NR_MODE32, 'I'), (NR_BITS_PER_WORD, 'B'), (NR_MAX_SPEED_HZ, 'I'))

    def __init__(self, path):
        self.fd = os.open(path, os.O_RDWR)
        self.saved = []
        self.hz = TARGET_HZ
        self.bufsiz = read_bufsiz()
        try:
            for number, typecode in self.PARAMS:
                self.saved.append((number, typecode, self._get(number, typecode)))
            self._set(NR_MODE32, 'I', 0)        # mode 0, MSB first
            self._set(NR_BITS_PER_WORD, 'B', 8)
            self.set_hz(TARGET_HZ)
        except BaseException:
            self.close()
            raise

    def _get(self, number, typecode):
        buf = array.array(typecode, [0])
        fcntl.ioctl(self.fd, ioc(IOC_READ, number, buf.itemsize), buf, True)
        return buf[0]

    def _set(self, number, typecode, value):
        buf = array.array(typecode, [value])
        fcntl.ioctl(self.fd, ioc(IOC_WRITE, number, buf.itemsize), buf, True)

    def set_hz(self, hz):
        hz = int(max(MIN_HZ, min(MAX_HZ, hz)))
        self._set(NR_MAX_SPEED_HZ, 'I', hz)
        self.hz = hz

    def write(self, data):
        """One continuous transfer. Returns how long it took, in seconds."""
        if len(data) > self.bufsiz:
            raise OSError(f'Frame is {len(data)} bytes but spidev bufsiz is '
                          f'{self.bufsiz}; use fewer LEDs.')
        start = time.perf_counter()
        sent = os.write(self.fd, data)
        elapsed = time.perf_counter() - start
        if sent != len(data):
            raise OSError('Incomplete SPI transfer.')
        return elapsed

    def close(self):
        if self.fd is None:
            return
        for number, typecode, old in reversed(self.saved):
            try:
                self._set(number, typecode, old)
            except OSError as exc:
                print(f'Note: could not restore SPI setting {number}: {exc}',
                      file=sys.stderr)
        os.close(self.fd)
        self.fd = None


def measure_rate(spi, reps=5):
    """Actual SPI bit rate, from timing transfers of zeros (LEDs ignore them)."""
    n = min(spi.bufsiz, 4096)
    zeros = bytes(n)
    fastest = min(spi.write(zeros) for _ in range(reps))
    return n * 8 / fastest


def tune(spi, verbose=True):
    """Adjust the requested speed until the measured rate is near 2.4 MHz."""
    request = spi.hz
    rate = 0.0
    for _ in range(6):
        spi.set_hz(request)
        rate = measure_rate(spi)
        if verbose:
            print(f'  requested {spi.hz / 1e6:.3f} MHz -> measured '
                  f'{rate / 1e6:.3f} MHz')
        ratio = rate / TARGET_HZ
        if abs(ratio - 1) <= TOLERANCE:
            return True
        request = spi.hz / ratio
    print(f'WARNING: could not get the SPI rate near 2.4 MHz (last measured '
          f'{rate / 1e6:.3f} MHz). LEDs may stay dark or show wrong colours.',
          file=sys.stderr)
    return False


class Monitor:
    """Watches the rate of real frames; re-tunes if the clock moves."""

    def __init__(self, enabled):
        self.enabled = enabled
        self.bad = 0

    def sent(self, spi, nbytes, elapsed):
        rate = nbytes * 8 / elapsed
        # Short frames include relatively more syscall overhead, so be lenient.
        if 0.80 * TARGET_HZ <= rate <= 1.20 * TARGET_HZ:
            self.bad = 0
            return
        self.bad += 1
        if self.bad >= 3 and self.enabled:
            print(f'SPI rate drifted to ~{rate / 1e6:.2f} MHz; re-tuning.')
            tune(spi, verbose=False)
            self.bad = 0


# ------------------------------------------------------- stop / busy helper

class Stop:
    requested = False


def on_signal(signum, frame):
    Stop.requested = True


def pause(seconds):
    """Sleep, waking early on Ctrl+C. Returns False if stopped."""
    end = time.monotonic() + seconds
    while not Stop.requested:
        left = end - time.monotonic()
        if left <= 0:
            return True
        time.sleep(min(left, 0.05))
    return False


def start_busy():
    """Fork a nice-19 process that spins so the CPU governor holds max clocks."""
    parent = os.getpid()
    pid = os.fork()
    if pid == 0:
        try:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            os.nice(19)
            while os.getppid() == parent:   # exits if the parent goes away
                for _ in range(200_000):
                    pass
        finally:
            os._exit(0)
    return pid


def stop_busy(pid):
    try:
        os.kill(pid, signal.SIGTERM)
        os.waitpid(pid, 0)
    except (ProcessLookupError, ChildProcessError):
        pass


# ------------------------------------------------------------------- modes

def off_frame(args):
    return build_frame([(0, 0, 0)] * args.leds, args.order)


def hold(spi, frame, monitor):
    """Resend a frame every 0.1 s (so a re-seated wire picks it up) until Ctrl+C."""
    while not Stop.requested:
        monitor.sent(spi, len(frame), spi.write(frame))
        pause(0.1)


def run_test(spi, args, monitor):
    b = args.brightness
    pattern = [(b, 0, 0), (0, b, 0), (0, 0, b), (b, b, b)] * 2
    pixels = pattern[:args.leds] + [(0, 0, 0)] * max(0, args.leds - len(pattern))
    print('Showing LEDs 0-7 as red, green, blue, white, red, green, blue, white.')
    print('LED 0 is the one nearest the input wires. Ctrl+C to clear and exit.')
    hold(spi, build_frame(pixels, args.order), monitor)


def run_fill(spi, args, monitor):
    b = args.brightness
    print(f'Filling {args.leds} LEDs red at {b}/255. Ctrl+C to clear and exit.')
    for lit in range(1, args.leds + 1):
        if Stop.requested:
            return
        pixels = [(b, 0, 0)] * lit + [(0, 0, 0)] * (args.leds - lit)
        frame = build_frame(pixels, args.order)
        monitor.sent(spi, len(frame), spi.write(frame))
        if not pause(0.03):
            return
    print('Panel full. Ctrl+C to clear and exit.')
    hold(spi, frame, monitor)


def run_level(spi, args):
    high = b'\xff' * min(spi.bufsiz, 4096)
    print(f'Data line held HIGH for {args.seconds} s (Ctrl+C to stop early).')
    print('Multimeter (DC volts, black probe on GND):')
    print('  HCT125 pin 2 -> about 3.2 V   (Pi side OK)')
    print('  HCT125 pin 3 -> about 4.8-5 V (level shifter OK)')
    print('  panel DIN pad/wire -> about 4.8-5 V (data reaches the panel)')
    print('Random LEDs lighting up during this test is fine; it means data')
    print('is reaching the panel. The panel is cleared afterwards.')
    end = time.monotonic() + args.seconds
    while not Stop.requested and time.monotonic() < end:
        spi.write(high)
    print('Level test finished.')


def run_tool(cmd):
    exe = shutil.which(cmd[0])
    if not exe:
        return None
    try:
        out = subprocess.run([exe] + cmd[1:], capture_output=True, text=True,
                             timeout=5)
        return (out.stdout or out.stderr).strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return f'(failed: {exc})'


def read_text(path):
    try:
        with open(path, 'rb') as f:
            return f.read().decode(errors='replace').strip('\x00 \n')
    except OSError:
        return None


def core_clock():
    out = run_tool(['vcgencmd', 'measure_clock', 'core'])
    if out and '=' in out:
        try:
            return int(out.split('=')[1]) / 1e6
        except ValueError:
            pass
    return None


def spidev_users(path):
    users = []
    for pid in filter(str.isdigit, os.listdir('/proc')):
        if int(pid) == os.getpid():
            continue
        try:
            for fd in os.listdir(f'/proc/{pid}/fd'):
                if os.readlink(f'/proc/{pid}/fd/{fd}') == path:
                    users.append(pid)
                    break
        except OSError:
            continue
    return users


def run_check(args):
    print(f'Model: {read_text("/proc/device-tree/model") or "unknown"}')
    print(f'Python: {sys.version.split()[0]}')
    devs = sorted(d for d in os.listdir('/dev') if d.startswith('spidev'))
    print(f'SPI devices: {", ".join(devs) or "none (SPI is not enabled)"}')
    print(f'spidev bufsiz: {read_bufsiz()} bytes '
          f'(a {args.leds}-LED frame needs {args.leds * 9 + 2 * RESET_BYTES})')

    for pin in (10, 11, 8):
        out = run_tool(['pinctrl', 'get', str(pin)]) or \
            run_tool(['raspi-gpio', 'get', str(pin)])
        print(f'GPIO{pin}: {out or "(no pinctrl/raspi-gpio tool found)"}')
    print('  GPIO10 should say a0 / ALT0 / SPI0_MOSI. If it says "op" or "ip",')
    print('  another program has taken the pin away from SPI.')

    others = spidev_users(args.device)
    if others:
        print(f'Other processes with {args.device} open: PIDs {", ".join(others)}')

    gov = read_text('/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor')
    print(f'CPU governor: {gov or "unknown"}')

    idle_core = core_clock()
    try:
        spi = Spi(args.device)
    except FileNotFoundError:
        print(f'{args.device} does not exist; enable SPI first.')
        return 1
    except PermissionError:
        print(f'Permission denied opening {args.device}; try with sudo.')
        return 1
    try:
        idle_rate = measure_rate(spi)
        busy = start_busy()
        try:
            time.sleep(1.5)
            busy_core = core_clock()
            busy_rate = measure_rate(spi)
        finally:
            stop_busy(busy)
    finally:
        spi.close()

    def mhz(v):
        return 'unknown' if v is None else f'{v:.0f} MHz'
    print(f'Core clock: idle {mhz(idle_core)}, busy {mhz(busy_core)}')
    print(f'SPI rate at 2.400 MHz requested: idle {idle_rate / 1e6:.3f} MHz, '
          f'busy {busy_rate / 1e6:.3f} MHz')

    def ok(rate):
        return abs(rate / TARGET_HZ - 1) <= TOLERANCE
    print()
    if ok(idle_rate) and ok(busy_rate):
        print('SPI timing looks right, so the fault is most likely wiring or power.')
        print('Run "level" mode with a multimeter next.')
    elif abs(idle_rate / busy_rate - 1) > 0.10:
        print('The SPI rate changes with load. That alone can stop the panel')
        print('from working; "test" and "fill" modes compensate for it.')
    else:
        print('The SPI rate is off from 2.4 MHz. "test" and "fill" modes tune')
        print('the requested speed to correct it.')
    return 0


# -------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('mode', nargs='?', default='test',
                   choices=['check', 'level', 'test', 'fill', 'clear'])
    p.add_argument('--brightness', type=int, default=24,
                   help=f'0-{MAX_BRIGHTNESS} (default 24)')
    p.add_argument('--order', default='GRB',
                   choices=[''.join(o) for o in itertools.permutations('RGB')],
                   help='colour order the panel expects (default GRB)')
    p.add_argument('--leds', type=int, default=LED_COUNT)
    p.add_argument('--seconds', type=int, default=60, help='level mode duration')
    p.add_argument('--device', default=DEVICE)
    p.add_argument('--no-busy', action='store_true',
                   help="don't keep a CPU core busy to hold the clock steady")
    p.add_argument('--no-tune', action='store_true',
                   help='use 2.4 MHz as requested, without measuring')
    args = p.parse_args()
    args.brightness = max(0, min(MAX_BRIGHTNESS, args.brightness))

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    if args.mode == 'check':
        return run_check(args)

    busy = None
    spi = None
    status = 0
    try:
        if not args.no_busy:
            busy = start_busy()
            time.sleep(1.0)         # let the governor raise the clocks
        spi = Spi(args.device)
        if not args.no_tune:
            print('Tuning SPI rate (target 2.400 MHz):')
            tune(spi)
        monitor = Monitor(enabled=not args.no_tune)
        if args.mode == 'test':
            run_test(spi, args, monitor)
        elif args.mode == 'fill':
            run_fill(spi, args, monitor)
        elif args.mode == 'level':
            run_level(spi, args)
    except FileNotFoundError:
        print(f'{args.device} does not exist. Enable SPI '
              '(sudo raspi-config -> Interface Options -> SPI) and retry.',
              file=sys.stderr)
        status = 1
    except PermissionError:
        print(f'Permission denied for {args.device}. Run with sudo, or use an '
              'account in the spi group.', file=sys.stderr)
        status = 1
    except OSError as exc:
        print(f'SPI error: {exc}', file=sys.stderr)
        status = 1
    finally:
        if spi is not None:
            try:
                off = off_frame(args)
                spi.write(off)
                spi.write(off)
                print('Panel cleared.')
            except OSError as exc:
                print(f'Could not clear the panel: {exc}', file=sys.stderr)
            spi.close()
        if busy is not None:
            stop_busy(busy)
    return status


if __name__ == '__main__':
    sys.exit(main())
