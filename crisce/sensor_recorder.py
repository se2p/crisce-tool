"""
Records an IMU / LiDAR / camera dataset from the vehicles of a CRISCE simulation (BeamNG.tech v0.40,
BeamNGpy >= 1.37).

Usage from Simulation.initiateDrive():

    recorder = SensorRecorder(output_folder, sensors=("imu", "lidar", "camera"), sensor_hz=20)
    steps = recorder.stepsPerSample(physics_steps_per_second)   # physics steps between two samples
    recorder.attach(bng, {"red": vehicle_red, "blue": vehicle_blue})
    ...  every `steps` physics steps:  recorder.poll(sim_time)   # LiDAR/camera frame + IMU readings
    recorder.detach()
    recorder.writeMetadata(crash_metrics)                         # once CRISCE's evaluation is done

Output, per vehicle, in <output_folder>/sensors/<vehicle_id>/:

    imu.csv                       timestamp, accel_xyz (m/s^2), gyro_xyz (rad/s), pos_xyz (m), at 1 kHz
    lidar/frame_0001.npy          (N, 3) float32 point cloud, world coordinates (m)
    camera_rgb/frame_0001.png     RGB image
    camera_depth/frame_0001.npy   (H, W) float32 raw depth buffer (not metres), see sensor_metadata.json
    frames.csv                    frame number -> simulation time of the LiDAR/camera frames
    sensor_metadata.json          extrinsics, intrinsics, sampling rate and crash metrics

Sensor poses are given in the vehicle's local frame, BeamNG's convention: +Z up, -Y forward
(a sensor with dir (0, -1, 0) and up (0, 0, 1) looks straight ahead).
"""
import csv
import json
import math
import os

import numpy as np
from beamngpy.sensors import AdvancedIMU, Camera, Lidar

AVAILABLE_SENSORS = ("imu", "lidar", "camera")
STANDARD_GRAVITY = 9.80665

# Mounting points in the vehicle frame (metres): (pos, dir, up). -Y is forward, +Z is up.
FORWARD = (0, -1, 0)
UP = (0, 0, 1)
IMU_MOUNT = {"pos": (0.0, 0.0, 0.8), "dir": FORWARD, "up": UP}          # near the centre of mass
LIDAR_MOUNT = {"pos": (0.0, 0.0, 2.0), "dir": FORWARD, "up": UP}        # above the roof
CAMERA_MOUNT = {"pos": (0.0, -1.0, 1.4), "dir": FORWARD, "up": UP}      # behind the windscreen

LIDAR_SETTINGS = {"vertical_resolution": 64, "vertical_angle": 26.9, "horizontal_angle": 360,
                  "max_distance": 120, "density": 100}
CAMERA_FIELD_OF_VIEW_Y = 70.0
# The IMU samples the physics at this rate and every reading is written to imu.csv. Crash pulses last
# only tens of milliseconds, so sampling the IMU at --sensor-hz (e.g. every 50 ms) would miss them.
IMU_SAMPLE_HZ = 1000
CAMERA_NEAR_FAR = (0.05, 300.0)


def parseSensorList(text):
    """ 'imu,lidar' -> ('imu', 'lidar'); raises ValueError for unknown names. """
    names = [name.strip().lower() for name in text.split(",") if name.strip()]
    unknown = [name for name in names if name not in AVAILABLE_SENSORS]
    if unknown:
        raise ValueError("unknown sensor(s) {}; choose from {}".format(", ".join(unknown), ", ".join(AVAILABLE_SENSORS)))
    if not names:
        raise ValueError("no sensor selected; choose from {}".format(", ".join(AVAILABLE_SENSORS)))
    return tuple(dict.fromkeys(names))  # unique, in the given order


def parseResolution(text):
    """ '640x480' -> (640, 480) """
    try:
        width, height = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise ValueError("expected WIDTHxHEIGHT, e.g. 640x480, got {!r}".format(text))
    if width <= 0 or height <= 0:
        raise ValueError("resolution must be positive, got {!r}".format(text))
    return width, height


class SensorRecorder:

    def __init__(self, output_folder, sensors=AVAILABLE_SENSORS, sensor_hz=20, camera_resolution=(640, 480)):
        if sensor_hz <= 0:
            raise ValueError("sensor_hz must be positive, got {}".format(sensor_hz))
        self.output_folder = os.path.join(output_folder, "sensors")
        self.sensors = tuple(sensors)
        self.sensor_hz = sensor_hz
        self.camera_resolution = tuple(camera_resolution)
        self.steps_per_sample = None
        self.physics_steps_per_second = None
        self._vehicles = dict()       # colour -> per-vehicle recording state
        self._attached = False

    # ----------------------------------------------------------------------------------------------
    def stepsPerSample(self, physics_steps_per_second):
        """ Physics steps between two sensor samples; the effective rate is reported in the metadata. """
        self.physics_steps_per_second = physics_steps_per_second
        self.steps_per_sample = max(1, int(round(physics_steps_per_second / self.sensor_hz)))
        return self.steps_per_sample

    @property
    def effectiveHz(self):
        return self.physics_steps_per_second / self.steps_per_sample

    # ----------------------------------------------------------------------------------------------
    def attach(self, bng, vehicles):
        """ Creates the sensors on each vehicle ({colour: Vehicle}); call while the scenario is loaded. """
        if self.steps_per_sample is None:
            raise RuntimeError("call stepsPerSample() before attach()")
        period = 1.0 / self.effectiveHz
        for color, vehicle in vehicles.items():
            folder = os.path.join(self.output_folder, vehicle.vid)
            os.makedirs(folder, exist_ok=True)
            state = {"vehicle": vehicle, "folder": folder, "sensors": dict(), "frame": 0,
                     "frame_times": [], "imu_rows": 0, "imu_file": None, "imu_writer": None,
                     "peak_g": {"g": 0.0, "time": None, "accel": None}}
            prefix = "crisce_{}_".format(vehicle.vid)

            if "imu" in self.sensors:
                # Sampled at IMU_SAMPLE_HZ and collected at each poll; raw (unsmoothed) readings keep the
                # crash peaks
                state["sensors"]["imu"] = AdvancedIMU(prefix + "imu", bng, vehicle,
                                                      gfx_update_time=period,
                                                      physics_update_time=1.0 / IMU_SAMPLE_HZ,
                                                      pos=IMU_MOUNT["pos"], dir=IMU_MOUNT["dir"], up=IMU_MOUNT["up"],
                                                      is_using_gravity=False, is_visualised=False)
                state["imu_file"] = open(os.path.join(folder, "imu.csv"), "w", newline="")
                state["imu_writer"] = csv.writer(state["imu_file"])
                state["imu_writer"].writerow(["timestamp", "accel_x", "accel_y", "accel_z",
                                              "gyro_x", "gyro_y", "gyro_z", "pos_x", "pos_y", "pos_z"])
            if "lidar" in self.sensors:
                os.makedirs(os.path.join(folder, "lidar"), exist_ok=True)
                state["sensors"]["lidar"] = Lidar(prefix + "lidar", bng, vehicle,
                                                  requested_update_time=period,
                                                  pos=LIDAR_MOUNT["pos"], dir=LIDAR_MOUNT["dir"], up=LIDAR_MOUNT["up"],
                                                  is_rotate_mode=False, is_360_mode=True,
                                                  is_using_shared_memory=True, is_visualised=False,
                                                  is_annotated=False, **LIDAR_SETTINGS)
            if "camera" in self.sensors:
                os.makedirs(os.path.join(folder, "camera_rgb"), exist_ok=True)
                os.makedirs(os.path.join(folder, "camera_depth"), exist_ok=True)
                # Raw float depth: no shared memory and no integer depth, so that BeamNGpy returns
                # the depth buffer itself rather than an 8-bit visualisation
                state["sensors"]["camera"] = Camera(prefix + "camera", bng, vehicle,
                                                    requested_update_time=period,
                                                    pos=CAMERA_MOUNT["pos"], dir=CAMERA_MOUNT["dir"], up=CAMERA_MOUNT["up"],
                                                    resolution=self.camera_resolution,
                                                    field_of_view_y=CAMERA_FIELD_OF_VIEW_Y,
                                                    near_far_planes=CAMERA_NEAR_FAR,
                                                    is_using_shared_memory=False,
                                                    is_render_colours=True, is_render_annotations=False,
                                                    is_render_instance=False, is_render_depth=True,
                                                    integer_depth=False, postprocess_depth=False,
                                                    is_visualised=False)
            self._vehicles[color] = state
        self._attached = True

    # ----------------------------------------------------------------------------------------------
    def poll(self, sim_time):
        """ Polls every sensor of every vehicle and writes the samples to disk. """
        for state in self._vehicles.values():
            sensors = state["sensors"]
            if "imu" in sensors:
                self._writeImu(state, sensors["imu"].poll(), sim_time)
            if "lidar" in sensors or "camera" in sensors:
                state["frame"] += 1
                name = "frame_{:04d}".format(state["frame"])
                state["frame_times"].append((state["frame"], sim_time))
                if "lidar" in sensors:
                    points = np.asarray(sensors["lidar"].poll().get("pointCloud", np.empty((0, 3))), dtype=np.float32)
                    np.save(os.path.join(state["folder"], "lidar", name + ".npy"), points.reshape(-1, 3))
                if "camera" in sensors:
                    images = sensors["camera"].poll()
                    if images.get("colour") is not None:
                        images["colour"].convert("RGB").save(os.path.join(state["folder"], "camera_rgb", name + ".png"))
                    depth = images.get("depth")
                    if depth is not None:
                        np.save(os.path.join(state["folder"], "camera_depth", name + ".npy"),
                                np.asarray(depth, dtype=np.float32))

    def _writeImu(self, state, readings, sim_time):
        # BeamNGpy returns the readings since the last poll, as a dict keyed by index or as a list
        if isinstance(readings, dict):
            readings = [readings[key] for key in sorted(readings, key=lambda k: float(k))]
        readings = [r for r in readings or [] if isinstance(r, dict) and "accRaw" in r]
        if not readings:
            return
        # The IMU has its own clock: shift its readings so the newest one is at the simulation time of this
        # poll, which puts imu.csv on the same time base as frames.csv and CRISCE's sim_time
        offset = sim_time - max(r["time"] for r in readings)
        first_poll = state["imu_rows"] == 0
        for reading in sorted(readings, key=lambda r: r["time"]):
            timestamp = reading["time"] + offset
            if first_poll and timestamp < sim_time - self.steps_per_sample / self.physics_steps_per_second:
                continue  # readings buffered before the recording started (the run-up)
            accel = reading["accRaw"]
            gyro = reading["angVel"]
            pos = reading["pos"]
            state["imu_writer"].writerow([timestamp, *accel[:3], *gyro[:3], *pos[:3]])
            state["imu_rows"] += 1
            g = math.sqrt(sum(a * a for a in accel[:3])) / STANDARD_GRAVITY
            if g > state["peak_g"]["g"]:
                state["peak_g"] = {"g": g, "time": timestamp, "accel": list(accel[:3])}

    # ----------------------------------------------------------------------------------------------
    def detach(self):
        """ Removes the sensors from the simulation (frees shared memory) and closes the files. """
        for state in self._vehicles.values():
            for sensor in state["sensors"].values():
                try:
                    sensor.remove()
                except Exception:  # the simulator may already be gone; the files are still written
                    pass
            if state["imu_file"] is not None:
                state["imu_file"].close()
                state["imu_file"] = None
            with open(os.path.join(state["folder"], "frames.csv"), "w", newline="") as fp:
                writer = csv.writer(fp)
                writer.writerow(["frame", "timestamp"])
                writer.writerows(state["frame_times"])
        self._attached = False

    def writeMetadata(self, crash_metrics=None):
        """ Writes sensor_metadata.json for each vehicle (calibration, sampling and crash metrics). """
        for color, state in self._vehicles.items():
            sensors = dict()
            if "imu" in state["sensors"]:
                sensors["imu"] = {
                    "type": "AdvancedIMU",
                    "file": "imu.csv",
                    "extrinsics": IMU_MOUNT,
                    "samples": state["imu_rows"],
                    "sample_hz": IMU_SAMPLE_HZ,
                    "columns": {"timestamp": "simulation time (s), same time base as frames.csv",
                                "accel_*": "raw linear acceleration along the sensor axes (m/s^2), gravity excluded",
                                "gyro_*": "raw angular velocity about the sensor axes (rad/s)",
                                "pos_*": "sensor position in world coordinates (m)"},
                    "axes": "x: sensor forward (dir), y: sensor up (up), z: third axis of the right-handed sensor frame",
                    "peak_g_force": state["peak_g"],
                }
            if "lidar" in state["sensors"]:
                sensors["lidar"] = {
                    "type": "Lidar",
                    "folder": "lidar",
                    "format": "(N, 3) float32 numpy arrays, XYZ in world coordinates (m)",
                    "extrinsics": LIDAR_MOUNT,
                    "intrinsics": dict(LIDAR_SETTINGS, is_360_mode=True, is_using_shared_memory=True),
                    "frames": state["frame"],
                }
            if "camera" in state["sensors"]:
                width, height = self.camera_resolution
                fov_y = math.radians(CAMERA_FIELD_OF_VIEW_Y)
                fy = (height / 2) / math.tan(fov_y / 2)
                fx = fy  # square pixels
                sensors["camera"] = {
                    "type": "Camera",
                    "folders": {"rgb": "camera_rgb", "depth": "camera_depth"},
                    "extrinsics": CAMERA_MOUNT,
                    "intrinsics": {"width": width, "height": height,
                                   "field_of_view_y_deg": CAMERA_FIELD_OF_VIEW_Y,
                                   "field_of_view_x_deg": math.degrees(2 * math.atan(width / 2 / fx)),
                                   "fx": fx, "fy": fy, "cx": width / 2, "cy": height / 2,
                                   "near_far_planes_m": list(CAMERA_NEAR_FAR)},
                    "depth_format": "(H, W) float32 numpy arrays: BeamNG's depth buffer as BeamNGpy returns it, "
                                    "values in [0, 1], 1 where nothing is hit (sky). It increases with distance but "
                                    "is not linear in it, and its mapping to metres is not documented; use the "
                                    "LiDAR point clouds for metric distances.",
                    "frames": state["frame"],
                }
            metadata = {
                "vehicle_id": state["vehicle"].vid,
                "vehicle_color": color,
                "coordinate_conventions": {
                    "world": "BeamNG world frame: right-handed, +Z up, metres",
                    "vehicle": "sensor extrinsics are in the vehicle frame: +Z up, -Y forward, metres; "
                               "dir/up are the sensor's forward and up vectors",
                },
                "sampling": {"requested_hz": self.sensor_hz, "effective_hz": self.effectiveHz,
                             "physics_steps_per_second": self.physics_steps_per_second,
                             "physics_steps_per_sample": self.steps_per_sample,
                             "frame_timestamps": "frames.csv"},
                "sensors": sensors,
                "crash_metrics": crash_metrics,
            }
            with open(os.path.join(state["folder"], "sensor_metadata.json"), "w") as fp:
                json.dump(metadata, fp, indent=1, default=float)
