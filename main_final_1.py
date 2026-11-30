import csv
import os
import sys
import time
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
import serial
from serial.tools import list_ports

# ============================================================================
# 1. HARDWARE & CAPTURE CONFIGURATION
# ============================================================================
PORT = None                 # None = auto-detect ESP32, or e.g. "COM3" / "/dev/ttyUSB0"
BAUD_RATE = 115200
MIN_DIST_CM = 5.0           # TSD10 hardware blind zone (5 cm)
MAX_DIST_CM = 1000.0        # Extended 10 m ceiling for big-room scans
WAIT_FOR_SCAN_START = True  # Sync capture cleanly on ESP32 "SCAN_START"
PRINT_EVERY_N = 100         # Keep console fast during 15k-30k point scans

ESP32_USB_VIDS = {0x10C4, 0x1A86, 0x0403, 0x303A}

# ============================================================================
# 2. OFFLINE REPLAY & GEOMETRY CALIBRATION (NO RE-SCANNING NEEDED)
# ============================================================================
# Leave as None for live ESP32 capture, set a CSV path here, OR pass via CLI:
#   python main_final.py scan_20261130_xxxxxx.csv
REPLAY_CSV_PATH = "scan_20261130_013536.csv"

# Trim stalled servo travel limits (cuts piled-up dark-blue rims)
TRIM_START_PAN_DEG = 0.0    # Drop columns with Pan < this value
TRIM_END_PAN_DEG = 180.0    # Drop columns with Pan > this value
TRIM_TILT_MIN_DEG = 0.0     # Drop points near 0 deg straight-up pole (try 3.0-5.0 if stalled at top)
TRIM_TILT_MAX_DEG = 85.0    # Drop points near 90 deg level rim (try 80.0-85.0 to remove blue arc)

# Offline angular scale & horizon correction (flattens bowed walls/ceilings)
PAN_SCALE = 1.00            # Try 0.85 - 1.15 if flat walls curve horizontally
TILT_SCALE = 1.00           # Try 0.85 - 1.15 if walls/ceiling bow vertically
TILT_OFFSET_DEG = 0.0       # +/- degrees to tilt horizon until vertical walls are plumb

# ============================================================================
# 3. SCAN REFINEMENT & OBJECT SEPARATION PARAMETERS
#    Big Room (26k pts)  : JUMP=5.0, VOXEL=0.8, PLANE_DIST=3.5, MIN_PLANE=1200, EPS=6.0
#    Dark Miniature Box  : JUMP=3.0, VOXEL=0.3, PLANE_DIST=1.5, MIN_PLANE=400,  EPS=3.0
# ============================================================================
# Step A: Spherical-domain mixed-pixel veil cutter (1-step cliff + 2-step staircase)
ENABLE_MIXED_PIXEL_FILTER = True
MIXED_PIXEL_JUMP_CM = 5.0

# Step B: Edge-preserving 1D median smoother (removes ToF noise without blurring edges)
ENABLE_EDGE_PRESERVING_SMOOTH = True

# Step C: 3D Outlier cleanup
ENABLE_STAT_OUTLIER_FILTER = True
OUTLIER_NEIGHBORS = 20
OUTLIER_STD_RATIO = 1.5

ENABLE_RADIUS_OUTLIER_FILTER = True
RADIUS_OUTLIER_CM = 6.0     # Drops lonely sparks with fewer than MIN_NEIGHBORS inside this radius
RADIUS_MIN_NEIGHBORS = 6

# Step D: Voxel grid downsampling (evens out 7 us MG90S deadband striping; 0.0 = off)
VOXEL_SIZE_CM = 0.8

# Step E: RANSAC plane peeling (separates flat walls/floor/ceiling from foreground object)
ENABLE_RANSAC_WALL_PEEL = True
MAX_RANSAC_PLANES = 2       # 2 = back wall + floor/ceiling; set 3 for a corner room
RANSAC_PLANE_DIST_CM = 3.5  # Flatness thickness tolerance (cm)
RANSAC_MIN_PLANE_PTS = 1200 # Minimum points required to classify a surface as a wall/floor

# Step F: DBSCAN clustering on remaining foreground object points
DBSCAN_EPS_CM = 6.0
DBSCAN_MIN_POINTS = 30

# ============================================================================
# 4. VISUALIZATION & MESH EXPORT
# ============================================================================
# Initial color mode: "dbscan", "height", "depth", or "normals"
INITIAL_COLOR_MODE = "dbscan"
POINT_SIZE = 2.2            # Crisp rendering at 15k-30k points
SHOW_ORIGIN_AXES = True
POISSON_DEPTH = 8           # Surface mesh detail when pressing 'M' (7=smooth, 8=detailed, 9=heavy)
POISSON_TRIM_QUANTILE = 0.12  # Trims low-density bubble artifacts across open occlusion shadows


# ============================================================================
# SERIAL CAPTURE & CSV I/O
# ============================================================================
def find_target_port(preferred_port):
    ports = list(list_ports.comports())
    if preferred_port:
        for p in ports:
            if p.device.lower() == preferred_port.lower():
                return p.device
        return None

    for p in ports:
        desc = (p.description or "").upper()
        if (p.vid in ESP32_USB_VIDS) or any(
            tag in desc for tag in ("CP210", "CH340", "CH341", "UART", "ESP32", "USB SERIAL")
        ):
            return p.device
    return None


def wait_and_open_serial(preferred_port, baud):
    last_status = ""
    target_label = preferred_port if preferred_port else "ESP32 (auto-detect)"
    print(f"Waiting for {target_label}... Plug in the ESP32 (Ctrl+C to cancel).")

    while True:
        detected = find_target_port(preferred_port)
        if not detected:
            available = [p.device for p in list_ports.comports()]
            if preferred_port and available:
                status = f"Waiting for {preferred_port} (visible: {', '.join(available)})..."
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
    pan_list, tilt_list, dist_list = [], [], []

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
                            f"Pan: {pan:6.2f} deg | PolarTilt: {tilt:5.2f} deg | Dist: {dist:6.2f} cm",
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

    print(f"Loaded {len(pan_list):,} raw points from {csv_path}")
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


# ============================================================================
# SPHERICAL-DOMAIN REFINEMENT (RUNS BEFORE XYZ CONVERSION)
# ============================================================================
def filter_mixed_pixels(pans, tilts, dists, max_jump_cm):
    """Cuts both 1-step cliffs and dense 2-step ToF mixed-pixel staircases."""
    if len(dists) < 4:
        return pans, tilts, dists

    keep = np.ones(len(dists), dtype=bool)

    # 1-step vertical jump inside the same Pan column
    same_col_1 = np.abs(np.diff(pans)) < 0.05
    jumps_1 = same_col_1 & (np.abs(np.diff(dists)) > max_jump_cm)
    keep[:-1] &= ~jumps_1
    keep[1:] &= ~jumps_1

    # 2-step ramp check catches gradual beam-overlap bridges at 7-10 us density
    same_col_2 = np.abs(pans[2:] - pans[:-2]) < 0.05
    jumps_2 = same_col_2 & (np.abs(dists[2:] - dists[:-2]) > max_jump_cm * 1.5)
    keep[1:-1] &= ~jumps_2

    kept = int(np.count_nonzero(keep))
    removed = int(len(dists) - kept)
    print(
        f"Mixed-pixel veil cutter (jump > {max_jump_cm:.1f} cm): "
        f"{len(dists):,} -> {kept:,} pts ({removed:,} veil pts removed)"
    )
    return pans[keep], tilts[keep], dists[keep]


def edge_preserving_median_smooth(pans, tilts, dists, max_jump_cm):
    """3-tap 1D median along each Pan column, skipping sharp depth edges."""
    if len(dists) < 3:
        return dists

    smoothed = dists.copy()
    same_prev = np.abs(pans[1:-1] - pans[:-2]) < 0.05
    same_next = np.abs(pans[2:] - pans[1:-1]) < 0.05
    no_edge = (
        same_prev
        & same_next
        & (np.abs(dists[1:-1] - dists[:-2]) <= max_jump_cm)
        & (np.abs(dists[2:] - dists[1:-1]) <= max_jump_cm)
    )

    triplets = np.vstack((dists[:-2], dists[1:-1], dists[2:]))
    med = np.median(triplets, axis=0)
    smoothed[1:-1] = np.where(no_edge, med, dists[1:-1])

    adjusted = int(np.count_nonzero(no_edge))
    print(f"Edge-preserving 1D median smooth: denoised {adjusted:,} interior surface points")
    return smoothed


# ============================================================================
# 3D POINT CLOUD RECONSTRUCTION, SEGMENTATION & COLORING
# ============================================================================
def segment_walls_and_objects(pcd):
    """Peels dominant flat walls/floors via RANSAC, then runs DBSCAN on foreground objects."""
    n_pts = len(pcd.points)
    wall_mask = np.zeros(n_pts, dtype=bool)
    fg_labels = np.full(n_pts, -1, dtype=np.int32)  # -2 = wall, -1 = noise, >=0 = object ID

    orig_indices = np.arange(n_pts)
    remaining = pcd

    if ENABLE_RANSAC_WALL_PEEL:
        for p_idx in range(MAX_RANSAC_PLANES):
            if len(remaining.points) < RANSAC_MIN_PLANE_PTS:
                break
            _, inliers = remaining.segment_plane(
                distance_threshold=RANSAC_PLANE_DIST_CM,
                ransac_n=3,
                num_iterations=1000,
            )
            if len(inliers) < RANSAC_MIN_PLANE_PTS:
                break

            wall_mask[orig_indices[inliers]] = True
            fg_labels[orig_indices[inliers]] = -2

            keep_mask = np.ones(len(orig_indices), dtype=bool)
            keep_mask[inliers] = False
            orig_indices = orig_indices[keep_mask]
            remaining = remaining.select_by_index(inliers, invert=True)
            print(f"RANSAC plane {p_idx + 1}: peeled {len(inliers):,} wall/floor points")

    if len(remaining.points) > 0:
        labels = np.array(
            remaining.cluster_dbscan(
                eps=DBSCAN_EPS_CM,
                min_points=DBSCAN_MIN_POINTS,
                print_progress=False,
            )
        )
        fg_labels[orig_indices] = labels
        num_clusters = int(labels.max() + 1) if labels.size and labels.max() >= 0 else 0
        fg_noise = int(np.count_nonzero(labels < 0))
        print(
            f"DBSCAN foreground objects (eps={DBSCAN_EPS_CM} cm, min_pts={DBSCAN_MIN_POINTS}): "
            f"{num_clusters} separated object(s), {fg_noise:,} unclustered pts"
        )
    else:
        num_clusters = 0
        print("DBSCAN: no non-wall points remained (lower RANSAC_MIN_PLANE_PTS or disable wall peel).")

    return wall_mask, fg_labels, num_clusters


def compute_color_maps(pcd, wall_mask, fg_labels, num_clusters):
    pts = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)

    # 1. DBSCAN segmented colors (walls = medium gray, noise = dark gray, objects = bright RGB)
    rng = np.random.default_rng(42)
    palette = rng.uniform(0.30, 1.0, size=(max(num_clusters, 1), 3))
    dbscan_colors = np.full((len(pts), 3), 0.18, dtype=np.float64)
    dbscan_colors[wall_mask] = [0.38, 0.38, 0.38]
    valid_obj = fg_labels >= 0
    if np.any(valid_obj):
        dbscan_colors[valid_obj] = palette[fg_labels[valid_obj]]

    # 2. Height (Z) jet colormap
    z_vals = pts[:, 2]
    z_min, z_max = float(np.min(z_vals)), float(np.max(z_vals))
    norm_z = (z_vals - z_min) / (z_max - z_min) if z_max > z_min else np.full_like(z_vals, 0.5)
    height_colors = plt.get_cmap("jet")(norm_z)[:, :3]

    # 3. Radial depth turbo colormap
    radii = np.linalg.norm(pts, axis=1)
    r_min, r_max = float(np.min(radii)), float(np.max(radii))
    norm_r = (radii - r_min) / (r_max - r_min) if r_max > r_min else np.full_like(radii, 0.5)
    depth_colors = plt.get_cmap("turbo")(norm_r)[:, :3]

    # 4. Surface normal orientation colormap (highlights flat planes & 90 deg corners)
    normal_colors = np.clip(0.5 * (normals + 1.0), 0.0, 1.0)

    return {
        "dbscan": dbscan_colors,
        "height": height_colors,
        "depth": depth_colors,
        "normals": normal_colors,
    }


def build_point_cloud(pans, tilts, dists):
    # 1. Trim stalled edges / dark-blue boundary arcs
    before = len(pans)
    trim_mask = (
        (pans >= TRIM_START_PAN_DEG)
        & (pans <= TRIM_END_PAN_DEG)
        & (tilts >= TRIM_TILT_MIN_DEG)
        & (tilts <= TRIM_TILT_MAX_DEG)
    )
    pans, tilts, dists = pans[trim_mask], tilts[trim_mask], dists[trim_mask]
    if len(pans) != before:
        print(f"Angular trim: {before:,} -> {len(pans):,} pts")

    # 2. Cut ToF mixed-pixel edge bridges before smoothing/conversion
    if ENABLE_MIXED_PIXEL_FILTER:
        pans, tilts, dists = filter_mixed_pixels(pans, tilts, dists, MIXED_PIXEL_JUMP_CM)

    # 3. Edge-preserving 1D median denoise
    if ENABLE_EDGE_PRESERVING_SMOOTH:
        dists = edge_preserving_median_smooth(pans, tilts, dists, MIXED_PIXEL_JUMP_CM)

    if len(dists) == 0:
        print("[Error] Spherical filtering removed all points. Relax trim or MIXED_PIXEL_JUMP_CM.")
        sys.exit(1)

    # 4. Offline angular calibration (un-bow flat walls mathematically)
    cal_pans = pans * PAN_SCALE
    elevation = 90.0 - tilts
    cal_tilts = 90.0 - (elevation * TILT_SCALE + TILT_OFFSET_DEG)

    pan_rad = np.radians(cal_pans)
    tilt_rad = np.radians(cal_tilts)

    # Polar convention: Tilt = 90 deg (level forward -> XY plane), Tilt = 0 deg (straight up -> +Z)
    x = dists * np.sin(tilt_rad) * np.cos(pan_rad)
    y = dists * np.sin(tilt_rad) * np.sin(pan_rad)
    z = dists * np.cos(tilt_rad)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.column_stack((x, y, z)))

    # 5. 3D Statistical + Radius Outlier Filtering
    if ENABLE_STAT_OUTLIER_FILTER and len(pcd.points) > OUTLIER_NEIGHBORS:
        before = len(pcd.points)
        pcd, _ = pcd.remove_statistical_outlier(
            nb_neighbors=OUTLIER_NEIGHBORS,
            std_ratio=OUTLIER_STD_RATIO,
        )
        print(f"Statistical outlier filter: {before:,} -> {len(pcd.points):,} pts")

    if ENABLE_RADIUS_OUTLIER_FILTER and len(pcd.points) > RADIUS_MIN_NEIGHBORS:
        before = len(pcd.points)
        pcd, _ = pcd.remove_radius_outlier(
            nb_points=RADIUS_MIN_NEIGHBORS,
            radius=RADIUS_OUTLIER_CM,
        )
        print(f"Radius outlier filter (r={RADIUS_OUTLIER_CM} cm): {before:,} -> {len(pcd.points):,} pts")

    # 6. Voxel Grid Downsampling (smooths out 7 us MG90S deadband striping)
    if VOXEL_SIZE_CM > 0.0 and len(pcd.points) > 0:
        before = len(pcd.points)
        pcd = pcd.voxel_down_sample(voxel_size=VOXEL_SIZE_CM)
        print(f"Voxel downsample ({VOXEL_SIZE_CM} cm): {before:,} -> {len(pcd.points):,} pts")

    if len(pcd.points) == 0:
        print("[Error] 3D filtering removed all points. Relax outlier or radius settings.")
        sys.exit(1)

    # 7. Estimate surface normals oriented toward scanner origin [0, 0, 0]
    normal_radius = max(12.0, VOXEL_SIZE_CM * 10.0)
    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=normal_radius, max_nn=24)
    )
    pcd.orient_normals_towards_camera_location(camera_location=np.array([0.0, 0.0, 0.0]))

    # 8. Segment walls/floor vs. foreground objects & precompute color maps
    wall_mask, fg_labels, num_clusters = segment_walls_and_objects(pcd)
    color_maps = compute_color_maps(pcd, wall_mask, fg_labels, num_clusters)

    start_mode = INITIAL_COLOR_MODE if INITIAL_COLOR_MODE in color_maps else "dbscan"
    pcd.colors = o3d.utility.Vector3dVector(color_maps[start_mode])

    return pcd, color_maps, start_mode, wall_mask, fg_labels


def export_poisson_mesh(target_pcd, output_prefix):
    """Builds a density-trimmed 3D Poisson surface mesh and saves both .ply and .obj."""
    if len(target_pcd.points) < 100:
        print("[Mesh] Not enough points (<100) to reconstruct a surface mesh.")
        return

    print(f"[Mesh] Running Poisson reconstruction (depth={POISSON_DEPTH}) on {len(target_pcd.points):,} pts...")
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        target_pcd, depth=POISSON_DEPTH
    )
    densities = np.asarray(densities)
    trim_mask = densities < np.quantile(densities, POISSON_TRIM_QUANTILE)
    mesh.remove_vertices_by_mask(trim_mask)
    mesh.compute_vertex_normals()

    ply_path = f"{output_prefix}_mesh.ply"
    obj_path = f"{output_prefix}_mesh.obj"
    o3d.io.write_triangle_mesh(ply_path, mesh)
    o3d.io.write_triangle_mesh(obj_path, mesh)
    print(f"[Mesh] Saved -> {ply_path} and {obj_path} ({len(mesh.triangles):,} triangles)")


# ============================================================================
# INTERACTIVE OPEN3D VIEWER
# ============================================================================
def render_point_cloud(full_pcd, color_maps, start_mode, wall_mask, fg_labels, output_prefix):
    modes = ["dbscan", "height", "depth", "normals"]
    state = {
        "mode_idx": modes.index(start_mode),
        "show_walls": True,
    }

    full_pts = np.asarray(full_pcd.points)
    full_normals = np.asarray(full_pcd.normals)
    fg_mask = ~wall_mask

    # Separate mutable display cloud so toggling walls never destroys original data
    display_pcd = o3d.geometry.PointCloud()
    display_pcd.points = o3d.utility.Vector3dVector(full_pts)
    display_pcd.normals = o3d.utility.Vector3dVector(full_normals)
    display_pcd.colors = o3d.utility.Vector3dVector(color_maps[start_mode])

    def update_display(vis):
        mode = modes[state["mode_idx"]]
        if state["show_walls"] or not np.any(fg_mask):
            idx = slice(None)
        else:
            idx = fg_mask

        display_pcd.points = o3d.utility.Vector3dVector(full_pts[idx])
        display_pcd.normals = o3d.utility.Vector3dVector(full_normals[idx])
        display_pcd.colors = o3d.utility.Vector3dVector(color_maps[mode][idx])
        vis.update_geometry(display_pcd)

    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(
        window_name=(
            f"ESP32 TSD10 3D LiDAR ({len(full_pts):,} pts) | "
            "[C] Color  [W] Walls  [L] Light  [E] Export Obj  [M] Mesh"
        ),
        width=1280,
        height=720,
    )
    vis.add_geometry(display_pcd)

    if SHOW_ORIGIN_AXES:
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=10.0, origin=[0, 0, 0])
        vis.add_geometry(axes)

    opt = vis.get_render_option()
    opt.background_color = np.array([0.0, 0.0, 0.0])
    opt.point_size = POINT_SIZE

    def on_cycle_color(v):
        state["mode_idx"] = (state["mode_idx"] + 1) % len(modes)
        print(f"Color mode -> {modes[state['mode_idx']].upper()}")
        update_display(v)
        return False

    def on_toggle_walls(v):
        if not np.any(wall_mask):
            print("No RANSAC walls were peeled in this scan.")
            return False
        if not np.any(fg_mask):
            print("No foreground points left to display if walls are hidden.")
            return False
        state["show_walls"] = not state["show_walls"]
        label = "SHOWN (full room)" if state["show_walls"] else "HIDDEN (foreground objects only)"
        print(f"Walls/Floor -> {label}")
        update_display(v)
        return False

    def on_export_objects(v):
        obj_mask = fg_labels >= 0
        if not np.any(obj_mask):
            print("[Export] No clustered foreground objects found.")
            return False
        obj_pcd = full_pcd.select_by_index(np.where(obj_mask)[0])
        obj_path = f"{output_prefix}_objects_only.ply"
        o3d.io.write_point_cloud(obj_path, obj_pcd)
        print(f"[Export] Saved isolated foreground object(s) -> {obj_path} ({len(obj_pcd.points):,} pts)")
        return False

    def on_export_mesh(v):
        # Meshes whatever is currently visible (isolated object if walls are hidden, or full room)
        suffix = f"{output_prefix}_objects" if not state["show_walls"] else output_prefix
        export_poisson_mesh(display_pcd, suffix)
        return False

    vis.register_key_callback(ord("C"), on_cycle_color)
    vis.register_key_callback(ord("W"), on_toggle_walls)
    vis.register_key_callback(ord("E"), on_export_objects)
    vis.register_key_callback(ord("M"), on_export_mesh)

    print("\nViewer controls:")
    print("  Drag / Scroll : Rotate & Zoom")
    print("  C             : Cycle colors (DBSCAN -> Height -> Depth -> Normals)")
    print("  W             : Toggle Walls/Floor ON/OFF (isolate foreground object)")
    print("  L             : Toggle 3D normal shading")
    print("  + / -         : Increase / decrease point size")
    print("  E             : Export isolated foreground object(s) to *_objects_only.ply")
    print("  M             : Reconstruct & save 3D surface mesh (.ply + .obj) of current view")
    vis.run()
    vis.destroy_window()


def main():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    replay_path = sys.argv[1] if len(sys.argv) > 1 else REPLAY_CSV_PATH

    if replay_path:
        pans, tilts, dists = load_csv_data(replay_path)
        output_prefix = os.path.splitext(os.path.basename(replay_path))[0] + "_refined"
    else:
        pans, tilts, dists = collect_serial_data()
        save_raw_csv(pans, tilts, dists, f"scan_{stamp}.csv")
        output_prefix = f"scan_{stamp}"

    pcd, color_maps, start_mode, wall_mask, fg_labels = build_point_cloud(pans, tilts, dists)

    ply_filename = f"{output_prefix}.ply"
    o3d.io.write_point_cloud(ply_filename, pcd)
    print(f"Saved refined cloud -> {ply_filename}")

    render_point_cloud(pcd, color_maps, start_mode, wall_mask, fg_labels, output_prefix)


if __name__ == "__main__":
    main()