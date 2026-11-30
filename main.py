import csv
import sys
import time
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import serial
from serial.tools import list_ports

# --- HARDWARE CONFIGURATION ---
# Leave as None to auto-detect the ESP32 port automatically.
# Or hardcode a specific port like "COM3" (Windows) / "/dev/ttyUSB0" (Linux).
PORT = None
BAUD_RATE = 115200
MIN_DIST_CM = 5.0       # Matches TSD10 5 cm blind zone
MAX_DIST_CM = 800.0     # Upper distance filter (cm)

# Wait for ESP32's "SCAN_START" signal after homing so scans always capture from Point #1
WAIT_FOR_SCAN_START = True

# Known USB-to-UART Vendor IDs used on ESP32 boards (CP210x, CH340, FTDI, Espressif)
ESP32_USB_VIDS = {0x10C4, 0x1A86, 0x0403, 0x303A}

# --- REPLAY MODE (OPTIONAL) ---
# Set to None for live ESP32 scanning, or a saved CSV path to re-render offline.
REPLAY_CSV_PATH = None

# --- POINT CLOUD SCALING & VISUALIZATION ---
# Quick 165-600 pt test: VOXEL_SIZE_CM = 0.0, ENABLE_OUTLIER_FILTER = False, POINT_SIZE = 4.5
# Final 20k-30k scan:    VOXEL_SIZE_CM = 0.8, ENABLE_OUTLIER_FILTER = True,  POINT_SIZE = 2.5
VOXEL_SIZE_CM = 0.0
ENABLE_OUTLIER_FILTER = False
OUTLIER_NEIGHBORS = 16
OUTLIER_STD_RATIO = 2.0

POINT_SIZE = 4.5
SHOW_ORIGIN_AXES = True
PRINT_EVERY_N = 10      # Set to 50 or 100 during 20k-30k point scans


def find_target_port(preferred_port):
    """Returns a matching serial device name, or None if not yet connected."""
    ports = list(list_ports.comports())

    if preferred_port:
        for p in ports:
            if p.device.lower() == preferred_port.lower():
                return p.device
        return None

    # Auto-detect ESP32 USB-UART adapter
    for p in ports:
        desc = (p.description or "").upper()
        if (p.vid in ESP32_USB_VIDS) or any(
            tag in desc for tag in ("CP210", "CH340", "CH341", "UART", "ESP32", "USB SERIAL")
        ):
            return p.device

    return None


def wait_and_open_serial(preferred_port, baud):
    """Blocks cleanly until the ESP32 is connected and its COM port opens."""
    last_status = ""
    target_label = preferred_port if preferred_port else "ESP32 (auto-detect)"
    print(f"Waiting for {target_label}... Plug in the ESP32 (Ctrl+C to cancel).")

    while True:
        detected = find_target_port(preferred_port)

        if not detected:
            available = [p.device for p in list_ports.comports()]
            if preferred_port and available:
                status = f"Waiting for {preferred_port} (currently visible: {', '.join(available)})..."
            else:
                status = f"Waiting for {target_label}..."
            if status != last_status:
                print(status)
                last_status = status
            time.sleep(0.5)
            continue

        try:
            ser = serial.Serial(detected, baud, timeout=1.0)
            time.sleep(0.2)
            ser.reset_input_buffer()
            print(f"Connected on {detected} at {baud} baud!")
            return ser
        except serial.SerialException:
            status = f"Found {detected}, waiting for port to become free (close Arduino Serial Monitor)..."
            if status != last_status:
                print(status)
                last_status = status
            time.sleep(0.5)


def collect_serial_data():
    """Waits for ESP32 connection, syncs on SCAN_START, and records until SCAN_COMPLETE."""
    pan_list = []
    tilt_list = []
    dist_list = []

    try:
        ser = wait_and_open_serial(PORT, BAUD_RATE)
    except KeyboardInterrupt:
        print("\nCancelled while waiting for ESP32. Exiting.")
        sys.exit(0)

    recording = not WAIT_FOR_SCAN_START
    if WAIT_FOR_SCAN_START:
        print("Waiting for servos to finish homing and send SCAN_START...")
        print("(If the gimbal isn't moving, press the EN/RST button on the ESP32.)")

    try:
        with ser:
            while True:
                line = ser.readline().decode("utf-8", errors="ignore").strip()
                if not line:
                    continue

                if line == "SCAN_START":
                    pan_list.clear()
                    tilt_list.clear()
                    dist_list.clear()
                    recording = True
                    print("SCAN_START received — recording points...")
                    continue

                if line == "SCAN_COMPLETE":
                    if recording:
                        print(f"\nSCAN_COMPLETE received — {len(pan_list)} valid points captured.")
                        break
                    continue

                if not recording:
                    continue

                parts = line.split(",")
                if len(parts) != 3:
                    continue

                try:
                    pan = float(parts[0])
                    tilt = float(parts[1])
                    dist = float(parts[2])
                except ValueError:
                    continue

                if MIN_DIST_CM <= dist <= MAX_DIST_CM:
                    pan_list.append(pan)
                    tilt_list.append(tilt)
                    dist_list.append(dist)

                    count = len(pan_list)
                    if count == 1 or count % PRINT_EVERY_N == 0:
                        print(
                            f"\rCaptured: {count:6d} pts | "
                            f"Pan: {pan:6.2f}° | PolarTilt: {tilt:5.2f}° | Dist: {dist:6.2f} cm",
                            end="",
                            flush=True,
                        )

    except serial.SerialException as exc:
        print(f"\n[Warning] Serial connection lost mid-scan: {exc}")
        print(f"Keeping {len(pan_list)} points captured so far...")

    except KeyboardInterrupt:
        print(f"\nScan stopped manually — keeping {len(pan_list)} captured points.")

    if not pan_list:
        print("[Error] No valid LiDAR points were captured. Exiting.")
        sys.exit(1)

    return (
        np.asarray(pan_list, dtype=np.float64),
        np.asarray(tilt_list, dtype=np.float64),
        np.asarray(dist_list, dtype=np.float64),
    )


def load_csv_data(csv_path):
    """Loads previously recorded Pan,Tilt,Distance CSV data for offline tuning."""
    pan_list, tilt_list, dist_list = [], [], []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            dist = float(row["Distance"])
            if MIN_DIST_CM <= dist <= MAX_DIST_CM:
                pan_list.append(float(row["Pan"]))
                tilt_list.append(float(row["Tilt"]))
                dist_list.append(dist)

    if not pan_list:
        print(f"[Error] No valid points found in '{csv_path}'. Exiting.")
        sys.exit(1)

    print(f"Loaded {len(pan_list)} points from {csv_path}")
    return (
        np.asarray(pan_list, dtype=np.float64),
        np.asarray(tilt_list, dtype=np.float64),
        np.asarray(dist_list, dtype=np.float64),
    )


def save_raw_csv(pans, tilts, dists, filename):
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Pan", "Tilt", "Distance"])
        writer.writerows(zip(pans, tilts, dists))
    print(f"Saved raw scan log  -> {filename}")


def build_point_cloud(pans, tilts, dists):
    """Vectorized Spherical -> Cartesian conversion, filtering, downsampling, and coloring."""
    pan_rad = np.radians(pans)
    tilt_rad = np.radians(tilts)

    # Matched to ESP32 polar convention:
    # Tilt = 90 deg (level forward -> XY plane), Tilt = 0 deg (straight up -> +Z)
    x = dists * np.sin(tilt_rad) * np.cos(pan_rad)
    y = dists * np.sin(tilt_rad) * np.sin(pan_rad)
    z = dists * np.cos(tilt_rad)

    points = np.column_stack((x, y, z))

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)

    if ENABLE_OUTLIER_FILTER and len(pcd.points) > OUTLIER_NEIGHBORS:
        before = len(pcd.points)
        pcd, _ = pcd.remove_statistical_outlier(
            nb_neighbors=OUTLIER_NEIGHBORS,
            std_ratio=OUTLIER_STD_RATIO,
        )
        print(f"Outlier filter: {before} -> {len(pcd.points)} points")

    if VOXEL_SIZE_CM > 0.0:
        before = len(pcd.points)
        pcd = pcd.voxel_down_sample(voxel_size=VOXEL_SIZE_CM)
        print(f"Voxel downsample ({VOXEL_SIZE_CM} cm): {before} -> {len(pcd.points)} points")

    final_pts = np.asarray(pcd.points)
    if final_pts.size == 0:
        print("[Error] Filtering removed all points. Lower OUTLIER_STD_RATIO or VOXEL_SIZE_CM.")
        sys.exit(1)

    z_vals = final_pts[:, 2]
    z_min, z_max = float(np.min(z_vals)), float(np.max(z_vals))
    if z_max > z_min:
        norm_z = (z_vals - z_min) / (z_max - z_min)
    else:
        norm_z = np.full_like(z_vals, 0.5)

    cmap = plt.get_cmap("jet")
    colors = cmap(norm_z)[:, :3]
    pcd.colors = o3d.utility.Vector3dVector(colors)

    return pcd


def render_point_cloud(pcd):
    vis = o3d.visualization.Visualizer()
    vis.create_window(
        window_name=f"ESP32 TSD10 3D LiDAR Scan ({len(pcd.points):,} pts)",
        width=1280,
        height=720,
    )
    vis.add_geometry(pcd)

    if SHOW_ORIGIN_AXES:
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10.0, origin=[0, 0, 0])
        vis.add_geometry(axes)

    opt = vis.get_render_option()
    opt.background_color = np.array([0.0, 0.0, 0.0])
    opt.point_size = POINT_SIZE

    print("Rendering 3D point cloud. Drag to rotate, scroll to zoom, close window to exit.")
    vis.run()
    vis.destroy_window()


def main():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if REPLAY_CSV_PATH:
        pans, tilts, dists = load_csv_data(REPLAY_CSV_PATH)
    else:
        pans, tilts, dists = collect_serial_data()
        save_raw_csv(pans, tilts, dists, f"scan_{stamp}.csv")

    pcd = build_point_cloud(pans, tilts, dists)

    ply_filename = f"scan_{stamp}.ply"
    o3d.io.write_point_cloud(ply_filename, pcd)
    print(f"Saved 3D cloud      -> {ply_filename}")

    render_point_cloud(pcd)


if __name__ == "__main__":
    main()
