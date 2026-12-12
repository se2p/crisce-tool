import time
from beamngpy import BeamNGpy, Scenario, Road, Vehicle, angle_to_quat
from beamngpy.logging import BNGDisconnectedError
from beamngpy.sensors import Electrics, Damage, Timer
from kinematics import timeAlongRunUp
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox
import numpy as np
import math
import cv2
from shapely.geometry import MultiLineString, Polygon
import pandas as pd

class Simulation():

    def __init__(self, vehicles, roads, lane_nodes, kinematics, time_efficiency, output_folder,
                 car_length, car_width, car_length_sim, sketch_type_external, height, width,
                 crash_impact_model, sampling_frequency=10, socket_timeout=300.0, crash_timeout=10.0,
                 sensor_recorder=None):
        self.crash_analysis_log = dict()
        self.crash_analysis_log["vehicles"] = dict()
        self.crash_analysis_log["roads"] = dict()
        self.bng = None
        self.scenario = None
        self.log = dict()
        self.output_folder = output_folder
        self.vehicles = vehicles
        self.roads = roads
        self.lane_nodes = lane_nodes
        self.kinematics = kinematics
        self.time_efficiency = time_efficiency
        self.car_length = car_length
        self.car_width = car_width
        self.car_length_sim = car_length_sim
        self.sketch_type_external = sketch_type_external
        self.height = height
        self.width = width
        self.process_number = 0
        self.crash_impact_model = crash_impact_model
        # This decides how frequently (in simulation steps) CRISCE records the state of the simulated vehicles
        self.sampling_frequency = sampling_frequency
        # Seconds a single request to BeamNG.tech may block before raising TimeoutError
        # (None blocks forever, as BeamNGpy does by default)
        self.socket_timeout = socket_timeout
        # initiateDrive() gives up when the vehicles have not crashed this many simulated seconds
        # after the estimated crash time (Kinematics' time_to_impact)
        self.crash_timeout = crash_timeout
        # Optional SensorRecorder (IMU / LiDAR / camera dataset); None disables sensor recording
        self.sensor_recorder = sensor_recorder

    def setupBeamngSimulation(self, file, beamng_port, beamng_home, beamng_user):
        t0 = time.time()

        beamng = BeamNGpy('localhost', beamng_port, home=beamng_home, user=beamng_user,
                          socket_timeout=self.socket_timeout)
        try:
            # Connects to a running instance on this port, otherwise launches one from beamng_home
            beamng.open(launch=True)
        except (TimeoutError, BNGDisconnectedError) as e:
            beamng.close()  # terminate the process we may have launched
            raise TimeoutError("Could not connect to BeamNG.tech on port {} (home: {}): {}"
                               .format(beamng_port, beamng_home, e)) from e
        # Keep a handle right away, so that close() terminates the simulator if setup fails below
        self.bng = beamng

        try:
            scenario = self._buildScenario(file)
            scenario.make(beamng)
            beamng.scenario.load(scenario)
            # After loading, the simulator waits for further input to actually start
            beamng.scenario.start()
        except BaseException:
            self.close()
            raise

        t1 = time.time()
        print("loaded beamng scenario in =", t1 - t0)
        self.time_efficiency["beamng_loaded"] = t1 - t0
        return beamng, scenario

    def _buildScenario(self, file):
        """ Creates the BeamNG scenario (roads, vehicles and their sensors) from the processed sketch. """
        scenario = Scenario('smallgrid', "{}".format(file))
        distorted_height = self.height * self.car_length_sim / self.car_length

        road_id = ['main_road_1', 'main_road_2', 'main_road_3', 'main_road_4', 'main_road_5', 'main_road_6']
        for i, lane in enumerate(self.lane_nodes):
            road = Road('track_editor_C_center', rid=road_id[i], interpolate=True)
            # Each node is an (x, y, z, width) tuple
            road.add_nodes(*lane)
            scenario.add_road(road)

        for vehicle_color in self.vehicles:
            self.crash_analysis_log["vehicles"][vehicle_color] = dict()
            angle = self.vehicles[vehicle_color]["vehicle_info"]["0"]["angle_of_car"]
            orig_pos = self.vehicles[vehicle_color]["snapshots"][0]["center_of_car"]
            x = orig_pos[0] * self.car_length_sim / self.car_length
            y = distorted_height - (orig_pos[1] * self.car_length_sim / self.car_length)

            rot_quat = angle_to_quat((0, 0, -angle - 90))  # legacy `rot` Euler angles (degrees)
            kinematics = self.vehicles[vehicle_color].get("kinematics", {})
            if kinematics.get("spawn_point") is not None:
                # Moving vehicle: spawn at the start of its run-up, facing along it. With a yaw of g
                # (degrees, about +Z) a BeamNG vehicle faces (-sin g, -cos g), hence g = atan2(-hx, -hy).
                x, y = kinematics["spawn_point"]
                hx, hy = kinematics["spawn_heading"]
                rot_quat = angle_to_quat((0, 0, math.degrees(math.atan2(-hx, -hy))))

            vehicle = Vehicle("{}_vehicle".format(vehicle_color),
                              model='etk800',
                              license="{}_007".format(vehicle_color),
                              color=vehicle_color)
            # safe_spawn=False keeps the planned positions exactly (BeamNGpy would otherwise move
            # vehicles that overlap), and auto_enter=False keeps the player camera free so that
            # it does not override aerialViewCamera().
            scenario.add_vehicle(vehicle,
                                 pos=(round(x, 1), round(y, 1), 0),
                                 rot_quat=rot_quat,
                                 safe_spawn=False,
                                 auto_enter=False)
            # Each vehicle needs its own sensor instances
            vehicle.sensors.attach('electrics', Electrics())
            vehicle.sensors.attach('damage', Damage())
            vehicle.sensors.attach('timer', Timer())
            self.crash_analysis_log["vehicles"][vehicle_color]["vehicle"] = vehicle

        return scenario

    @staticmethod
    def _pollVehicle(vehicle):
        """
        Polls all sensors attached to the vehicle (including the built-in 'state' sensor) and returns
        them, so that both vehicle.sensors['electrics'|'damage'|'timer'] and vehicle.state are current.
        """
        vehicle.sensors.poll()
        return vehicle.sensors

    @staticmethod
    def _vehiclePose(vehicle):
        """
        Returns the vehicle's (pos, dir, up) from its last polled state as plain (x, y, z) tuples.

        All three are expressed in BeamNG.tech's world frame, which is right-handed with +Z pointing up:
        `pos` is the position of the vehicle's reference node, `dir` is the unit vector the vehicle's
        front points to and `up` is the unit vector of its roof. Tuples keep the values JSON-serialisable.
        """
        state = vehicle.state
        return tuple(state['pos']), tuple(state['dir']), tuple(state['up'])

    @staticmethod
    def _objectRows(rows):
        """
        Builds an (n_rows, n_cols) object array from rows that mix scalars with lists/arrays.
        NumPy >= 1.24 refuses to create such ragged arrays implicitly with np.array(rows).
        """
        n_cols = len(rows[0]) if len(rows) else 0
        table = np.empty((len(rows), n_cols), dtype=object)
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                table[i, j] = value
        return table

    @staticmethod
    def _toUnitColor(color):
        """ Converts a legacy (R, G, B, A) colour with 0-255 RGB channels into BeamNGpy's 0-1 range. """
        r, g, b, a = color
        if max(r, g, b) > 1:
            r, g, b = r / 255, g / 255, b / 255
        return (r, g, b, a)

    def aerialViewCamera(self):
        """ Aerial Camera setup for taking picture and monitoring the crash """
        width_of_coverage = max(self.height, self.width) * self.car_length_sim / self.car_length
        distorted_height = self.height * self.car_length_sim / self.car_length
        a_ratio = self.car_length_sim / self.car_length
        orig = [(self.height * a_ratio) // 2, (self.width * a_ratio) // 2]
        # cam_pos = (orig[0] - 10, self.height - orig[1], width_of_coverage - 20)
        cam_pos = (orig[0], distorted_height - orig[1], width_of_coverage)
        cam_dir = (0, 1, -60)
        self.bng.camera.set_free(cam_pos, cam_dir)

        # # Real World 3D picture of the crash sketch
        # cam = Camera(cam_pos, cam_dir, 80, (2048, 2048), near_far=(1, 4000), colour=True)
        # self.scenario.add_camera(cam, 'cam')
        # self.scenario.update()
        # frames = self.scenario.render_cameras()
        # plt.figure(figsize=(30, 30))
        # plt.imshow(np.asarray(frames['cam']['colour'].convert('RGB')))
        # plt.savefig(self.output_folder + '{}_aerial_camera.jpg'.format(self.process_number), dpi=150)
        # # plt.show()
        # plt.close()

    def plot_road(self, ax, print_road_values=True):
        # fig = plt.figure(figsize=(20, 17))
        # ax = fig.add_subplot(111)

        road_names_list = list(self.bng.scenario.get_roads().keys())
        road_geometry_edges = [self.bng.scenario.get_road_edges(road) for road in road_names_list]
        for i, road in enumerate(road_geometry_edges):
            self.crash_analysis_log["roads"][road_names_list[i]] = dict()

            left_edge_x = np.array([e['left'][0] for e in road])
            left_edge_y = np.array([e['left'][1] for e in road])
            right_edge_x = np.array([e['right'][0] for e in road])
            right_edge_y = np.array([e['right'][1] for e in road])
            simulation_road_width = np.sqrt(
                np.square(right_edge_x[0] - left_edge_x[0]) + np.square(right_edge_y[0] - left_edge_y[0]))
            x_min = min(left_edge_x.min(), right_edge_x.min())
            x_max = max(left_edge_x.max(), right_edge_x.max())
            y_min = min(left_edge_y.min(), right_edge_y.min())
            y_max = max(left_edge_y.max(), right_edge_y.max())
            simulation_road_length = np.sqrt(np.square(x_max - x_min) + np.square(y_max - y_min))
            if print_road_values:
                print("simulation_road_width = ", simulation_road_width)
                print("simulation_road_length = ", simulation_road_length)

            # simulation_road.append([simulation_road_width, simulation_road_length])
            self.crash_analysis_log["roads"][road_names_list[i]]["simulation_road_width"] = simulation_road_width
            self.crash_analysis_log["roads"][road_names_list[i]]["simulation_road_length"] = simulation_road_length

            x_min = x_min - 20  # We add/subtract 10 from the min/max coordinates to pad
            x_max = x_max + 20  # the area of the plot a bit
            y_min = y_min - 20
            y_max = y_max + 20
            ax.set_aspect('equal', 'datalim')
            # pyplot & bng coordinate systems have different origins
            ax.set_xlim(left=x_max, right=x_min)
            ax.set_ylim(bottom=y_max, top=y_min)  # so we flip them here
            ax.plot(left_edge_x, left_edge_y, 'k-')
            ax.plot(right_edge_x, right_edge_y, 'k-')
            # break

        # plt.gca().set_aspect("auto")
        # plt.axis(False)
        # plt.gca().invert_yaxis()
        # plt.gca().invert_xaxis()
        # plt.show()
        # plt.close()
        # plt.savefig("Internal_Validity\internal_road_7.jpg", bbox_inches='tight')
        # fig.savefig("Internal_Validity\internal_road_7.jpg", bbox_inches='tight')

    def getBboxRect(self, vehicle):
        bbox = vehicle.get_bbox()
        boundary_x = [
            bbox['front_bottom_left'][0],
            bbox['front_bottom_right'][0],
            bbox['rear_bottom_right'][0],
            bbox['rear_bottom_left'][0],
        ]
        boundary_y = [
            bbox['front_bottom_left'][1],
            bbox['front_bottom_right'][1],
            bbox['rear_bottom_right'][1],
            bbox['rear_bottom_left'][1],
        ]

        return bbox, boundary_x, boundary_y

    def extractingAngleUsingBbox(self, vehicle):
        bbox = self.getBboxRect(vehicle=vehicle)[0]
        fbl = bbox['front_bottom_left']
        fbr = bbox['front_bottom_right']
        rbr = bbox['rear_bottom_right']
        rbl = bbox['rear_bottom_left']
        ### Extracting the front the node and rear node of the car and using them for extracting the angle using arctan2
        front_node = ((fbl[0] + fbr[0]) / 2, (fbl[1] + fbr[1]) / 2)
        rear_node = ((rbl[0] + rbr[0]) / 2, (rbl[1] + rbr[1]) / 2)

        x = [(rear_node[0]), (front_node[0])]
        y = [(rear_node[1]), (front_node[1])]
        dy = y[1] - y[0]
        dx = x[1] - x[0]

        angle_of_vehicle = math.degrees(math.atan2(dy, dx))
        angle_of_vehicle = (-angle_of_vehicle if angle_of_vehicle < 0 else (-angle_of_vehicle + 360))
        angle_of_vehicle = -angle_of_vehicle + 360
        # print("angle = ", angle_of_vehicle)

        return angle_of_vehicle

    def computeTriangle(self, bbox):
        # format e.g [80.80281829833984, 15.481525421142578,   -0.031248807907104492]
        fbl = bbox['front_bottom_left']
        fbr = bbox['front_bottom_right']
        rbr = bbox['rear_bottom_right']
        rbl = bbox['rear_bottom_left']

        ### Midpoint of the Car
        mid_fbl_rbr = ((fbl[0] + rbr[0]) / 2, (fbl[1] + rbr[1]) / 2)
        mid_fbr_rbl = ((fbr[0] + rbl[0]) / 2, (fbr[1] + rbl[1]) / 2)

        tri_left = ((fbl[0] + mid_fbl_rbr[0]) / 2, (fbl[1] + mid_fbl_rbr[1]) / 2)
        tri_right = ((fbr[0] + mid_fbl_rbr[0]) / 2, (fbr[1] + mid_fbl_rbr[1]) / 2)
        tri_top = ((fbl[0] + fbr[0]) / 2, (fbl[1] + fbr[1]) / 2)

        return (tri_left, tri_right, tri_top)

    def centerOfRect(self, boundary_x, boundary_y):
        midpoint = (
            (boundary_x[0] + boundary_x[1] + boundary_x[2] + boundary_x[3]) / len(boundary_x),
            (boundary_y[0] + boundary_y[1] + boundary_y[2] + boundary_y[3]) / len(boundary_y)
        )
        return midpoint

    def plot_bbox_rect(self, ax, vehicle, bbox=None):
        if bbox is None:
            bbox, boundary_x, boundary_y = self.getBboxRect(vehicle=vehicle)
        else:
            boundary_x = [bbox[k][0] for k in ('front_bottom_left', 'front_bottom_right', 'rear_bottom_right', 'rear_bottom_left')]
            boundary_y = [bbox[k][1] for k in ('front_bottom_left', 'front_bottom_right', 'rear_bottom_right', 'rear_bottom_left')]
        midpoint = self.centerOfRect(boundary_x, boundary_y)
        print("midpoint = ", midpoint)

        if vehicle.vid == "red_vehicle":
            ax.fill(boundary_x, boundary_y, 'r-')
        else:
            ax.fill(boundary_x, boundary_y, 'b-')

        triangle_coord = self.computeTriangle(bbox)
        # print(triangle_coord)
        # ax.Polygon(np.array(triangle_coord), closed=False, color="blue", alpha=0.3, fill=True, edgecolor=None)
        poly = plt.Polygon(np.array(triangle_coord), closed=False, color="white", alpha=1, fill=True, edgecolor=None)
        circle = plt.Circle((midpoint[0], midpoint[1]), 0.4, color='green')
        ax.add_patch(circle)
        ax.add_patch(poly)

    def _captureVehicleState(self, vehicle):
        """ Current pose, bounding box and heading angle of a (just polled) vehicle. """
        pos, direction, up = self._vehiclePose(vehicle)
        return {"pos": pos, "dir": direction, "up": up, "bbox": self.getBboxRect(vehicle)[0],
                "angle": self.extractingAngleUsingBbox(vehicle)}

    def plotSimulationCrashSketch(self, states=None):
        """
        Records and plots the vehicles' initial state: `states` maps each colour to a state captured with
        _captureVehicleState() when the vehicle passed its sketch start; without it, the current state.
        """
        fig = plt.figure(figsize=(30, 20))
        plt.gca().set_aspect("auto")
        plt.axis('off')

        self.plot_road(plt.gca())
        # plot_script(plt.gca())

        for vehicle_color in self.vehicles:
            vehicle = self.crash_analysis_log["vehicles"][vehicle_color]["vehicle"]
            if states is None:
                self._pollVehicle(vehicle)
                state = self._captureVehicleState(vehicle)
            else:
                state = states[vehicle_color]
            self.plot_bbox_rect(plt.gca(), vehicle, bbox=state["bbox"])
            pos, angle = state["pos"], state["angle"]
            self.crash_analysis_log["vehicles"][vehicle_color]["initial_position"] = pos
            self.crash_analysis_log["vehicles"][vehicle_color]["initial_direction"] = angle
            self.crash_analysis_log["vehicles"][vehicle_color]["initial_dir_vector"] = state["dir"]
            self.crash_analysis_log["vehicles"][vehicle_color]["initial_up_vector"] = state["up"]
            self.crash_analysis_log["vehicles"][vehicle_color]["init_bbox"] = state["bbox"]
            # self.crash_analysis_log["vehicles"][vehicle_color]["center_of_bbox"]    = self.centerOfRect(self.getBboxRect(vehicle=vehicle)[1],
            #                                                                                             self.getBboxRect(vehicle=vehicle)[2])
            print(vehicle_color, "vehicle \n\tinitial_positions = ", pos)
            print("\tAngle =", angle)
            # self.plot_bbox_rect(plt.gca(), vehicle)

        plt.gca().invert_yaxis()
        plt.gca().invert_xaxis()
        plt.savefig(self.output_folder + '{}_sim_initial_pos_dir.jpg'.format(self.process_number), bbox_inches='tight')
        self.process_number += 1
        # plt.show()
        plt.close()

    def eulerToDegree(self, euler):
        return ((euler) / (2 * np.pi)) * 360

    def eulerToQuat(self, angle):
        """ Converts an euler angle in degree to quaternion. """
        angle = np.radians(angle)

        cy = np.cos(angle[2] * 0.5)
        sy = np.sin(angle[2] * 0.5)
        cp = np.cos(angle[1] * 0.5)
        sp = np.sin(angle[1] * 0.5)
        cr = np.cos(angle[0] * 0.5)
        sr = np.sin(angle[0] * 0.5)

        w = cr * cp * cy + sr * sp * sy
        x = sr * cp * cy - cr * sp * sy
        y = cr * sp * cy + sr * cp * sy
        z = cr * cp * sy - sr * sp * cy

        return (x, y, z, w)

    # ------------------------------------------------------------------------------------------
    # Arrival synchronisation: keeps both vehicles on course to reach the collision point together
    # ------------------------------------------------------------------------------------------
    SYNC_INTERVAL_S = 0.1        # simulated seconds between checks
    SYNC_TOLERANCE_S = 0.03      # predicted arrival difference that triggers a correction
    SYNC_STOP_DISTANCE_M = 2.0   # stop correcting when a vehicle is this close to its impact point

    def _initArrivalSync(self):
        """ Prepares the per-vehicle data used by _synchronizeArrival(); disabled unless both vehicles move. """
        self._sync = dict()
        for color in ("red", "blue"):
            kin = self.vehicles[color].get("kinematics", {})
            if not kin.get("moving") or kin.get("speed_m_s", 0) <= 0:
                self._sync = None  # a stationary vehicle: nothing to synchronise
                return
            self._sync[color] = {
                "path": np.asarray(kin["drive_path"], dtype=float),   # run-up followed by the trajectory
                "s": np.asarray(kin["drive_s"], dtype=float),         # distance from the spawn point
                "start": 0,
                "hint": 0,
                "s_impact": kin["impact_s"],
                "speed": kin["speed_m_s"],
                "runup_time": kin["runup_time"],
                "time_to_impact": kin["time_to_impact"],
                "delay": 0.0,                            # how much the vehicle's script has been delayed
            }
        self._last_sync_time = None

    @staticmethod
    def _progressAlongPath(entry, pos):
        """ Distance along the path (from the spawn point) of the projection of `pos`, searching forward. """
        path, s = entry["path"], entry["s"]
        p = np.asarray(pos[:2], dtype=float)
        best = (float("inf"), s[entry["hint"]], entry["hint"])
        for i in range(max(entry["start"], entry["hint"] - 2), min(len(path) - 1, entry["hint"] + 20)):
            a, b = path[i], path[i + 1]
            seg = b - a
            length2 = float(seg @ seg)
            u = 0.0 if length2 == 0 else min(1.0, max(0.0, float((p - a) @ seg) / length2))
            dist = float(np.linalg.norm(p - (a + u * seg)))
            if dist < best[0]:
                best = (dist, s[i] + u * (s[i + 1] - s[i]), i)
        entry["hint"] = best[2]
        return best[1]

    def _synchronizeArrival(self, now, positions, vehicles):
        """
        Predicts when each vehicle will reach its impact point from its actual progress, and delays the
        script of any vehicle that would arrive early, so that both arrive at the latest predicted time.
        A vehicle ahead of its script brakes to follow it, so only delays (never speed-ups) are applied.
        """
        if not self._sync:
            return
        if self._last_sync_time is not None and now - self._last_sync_time < self.SYNC_INTERVAL_S:
            return
        self._last_sync_time = now

        predicted, progress = dict(), dict()
        for color, entry in self._sync.items():
            s_now = self._progressAlongPath(entry, positions[color])
            if entry["s_impact"] - s_now < self.SYNC_STOP_DISTANCE_M:
                self._sync = None  # too close to the collision to correct any more
                return
            scheduled = timeAlongRunUp(s_now, entry["speed"], entry["runup_time"]) + entry["delay"]
            lag = max(now - scheduled, 0.0)
            predicted[color] = entry["time_to_impact"] + entry["delay"] + lag
            progress[color] = s_now

        target = max(predicted.values())
        for color, entry in self._sync.items():
            if target - predicted[color] <= self.SYNC_TOLERANCE_S:
                continue
            # New script from the vehicle's current position, arriving at the impact point at `target`
            t_impact = timeAlongRunUp(entry["s_impact"], entry["speed"], entry["runup_time"])
            script = list()
            for i in range(entry["start"], len(entry["path"])):
                if entry["s"][i] <= progress[color] + 0.5:
                    continue
                t = (target - now) - (t_impact - timeAlongRunUp(entry["s"][i], entry["speed"], entry["runup_time"]))
                t = max(t, script[-1]["t"] + 0.01 if script else 0.05)
                script.append({'x': float(entry["path"][i][0]), 'y': float(entry["path"][i][1]), 'z': 0, 't': float(t)})
            if len(script) < 3:  # BeamNG needs at least 3 nodes
                continue
            vehicles[color].ai.set_script(script, cling=False)
            print("t = {:.2f} s: delaying {} vehicle by {:.2f} s to arrive with the other vehicle at t = {:.2f} s"
                  .format(now, color, target - predicted[color], target))
            entry["delay"] = target - entry["time_to_impact"]

    def initiateDrive(self):
        for vehicle_color in self.vehicles:
            trajectories = self.vehicles[vehicle_color]["trajectories"]
            # The planned trajectory as a polyline plus a sphere per point (legacy add_debug_line)
            self.bng.debug.add_polyline(coordinates=trajectories["debug_trajectory"],
                                        rgba_color=self._toUnitColor(trajectories["point_colors"][0]),
                                        cling=True,
                                        offset=0.1)
            self.bng.debug.add_spheres(coordinates=[sphere[:3] for sphere in trajectories["spheres"]],
                                       radii=[sphere[3] for sphere in trajectories["spheres"]],
                                       rgba_colors=[self._toUnitColor(c) for c in trajectories["sphere_colors"]],
                                       cling=True,
                                       offset=0.1)

        #""" AI script must have at least 3 nodes """

        vehicle_red = self.crash_analysis_log["vehicles"]["red"]["vehicle"]
        vehicle_blue = self.crash_analysis_log["vehicles"]["blue"]["vehicle"]

        position_red = list()
        positions_blue = list()
        red_bbox = list()
        blue_bbox = list()
        speed_r = list()
        speed_b = list()
        direction_b = list()
        direction_r = list()
        up_r = list()
        up_b = list()
        sim_time_red = list()
        sim_time_blue = list()

        t0 = time.time()
        # 160 physics steps per simulated second; deterministic mode so that control.step(n)
        # advances the simulation by exactly n steps while it is paused. Pausing *before* sending
        # the scripts and velocities makes both vehicles start at the same simulated instant;
        # otherwise the simulation keeps running in real time between the commands.
        physics_steps_per_second = 160
        self.bng.settings.set_steps_per_second(physics_steps_per_second)
        self.bng.settings.set_deterministic()
        self.bng.control.pause()
        self.bng.ui.display_message("Drive Initiated !!!")

        # Physics steps between two loop iterations. With sensor recording, every iteration is one sensor
        # sample, so the stepping follows the requested sensor rate (e.g. 160 / 20 Hz = 8 steps).
        steps_per_iteration = self.sampling_frequency
        if self.sensor_recorder is not None:
            steps_per_iteration = self.sensor_recorder.stepsPerSample(physics_steps_per_second)
            self.sensor_recorder.attach(self.bng, {"red": vehicle_red, "blue": vehicle_blue})
            print("Recording sensors {} at {:.2f} Hz ({} physics steps per sample)".format(
                ", ".join(self.sensor_recorder.sensors), self.sensor_recorder.effectiveHz, steps_per_iteration))

        # Script nodes are {'x', 'y', 'z', 't'} dicts in world coordinates, 't' in seconds from now
        if (len(self.vehicles["red"]["snapshots"]) > 1):
            vehicle_red.ai.set_mode('manual')
            vehicle_red.ai.set_script(self.vehicles["red"]["trajectories"]["script_trajectory"], cling=False)

        if (len(self.vehicles["blue"]["snapshots"]) > 1):
            vehicle_blue.ai.set_mode('manual')
            vehicle_blue.ai.set_script(self.vehicles["blue"]["trajectories"]["script_trajectory"], cling=False)


        # Estimated crash time, in simulated seconds after the scripts start
        estimated_crash_time = max(self.vehicles[color].get("kinematics", {}).get("time_to_impact", 0.0)
                                   for color in ("red", "blue"))
        time_limit = estimated_crash_time + self.crash_timeout
        print("Estimated crash at t = {:.2f} s; giving up at t = {:.2f} s".format(estimated_crash_time, time_limit))

        # The drive is recorded and evaluated only once both vehicles have passed their sketch start
        # (at full speed), so the run-up does not affect CRISCE's metrics. Each vehicle's initial state is
        # captured at the sample closest to where it passes its sketch start.
        runup_time = max(self.vehicles[color].get("kinematics", {}).get("runup_time", 0.0)
                         for color in ("red", "blue"))
        start_trackers = dict()
        for color in ("red", "blue"):
            kin = self.vehicles[color].get("kinematics", {})
            if kin.get("drive_path"):
                start_trackers[color] = {"path": np.asarray(kin["drive_path"], dtype=float),
                                         "s": np.asarray(kin["drive_s"], dtype=float),
                                         "start": 0, "hint": 0, "target": kin["runup_length"], "previous": None}
        initial_states = dict()
        vehicles_by_color = {"red": vehicle_red, "blue": vehicle_blue}
        recording = False

        self._initArrivalSync()
        sim_start_time = None
        try:
            while True:
                red_sensors = self._pollVehicle(vehicle_red)
                blue_sensors = self._pollVehicle(vehicle_blue)
                now = red_sensors["timer"]["time"] - (sim_start_time if sim_start_time is not None else
                                                      red_sensors["timer"]["time"])
                no_damage_yet = red_sensors["damage"]["damage"] == 0 and blue_sensors["damage"]["damage"] == 0
                if sim_start_time is not None and no_damage_yet:
                    self._synchronizeArrival(now,
                                             {"red": self._vehiclePose(vehicle_red)[0],
                                              "blue": self._vehiclePose(vehicle_blue)[0]},
                                             {"red": vehicle_red, "blue": vehicle_blue})
                if not recording:
                    for color, vehicle in vehicles_by_color.items():
                        if color in initial_states:
                            continue
                        state = self._captureVehicleState(vehicle)
                        tracker = start_trackers.get(color)
                        if tracker is None:  # stationary: already at its sketch position
                            initial_states[color] = state
                            continue
                        progress = self._progressAlongPath(tracker, state["pos"])
                        if progress >= tracker["target"]:
                            previous = tracker["previous"]
                            if previous is not None and tracker["target"] - previous[0] < progress - tracker["target"]:
                                state = previous[1]
                            initial_states[color] = state
                            print("t = {:.2f} s: {} vehicle passed its sketch start at {:.1f} km/h".format(
                                now, color, (red_sensors if color == "red" else blue_sensors)["electrics"]["wheelspeed"] * 3.6))
                        else:
                            tracker["previous"] = (progress, state)
                    # Safety net: never wait more than 5 s past the planned end of the run-up
                    if not no_damage_yet or now > runup_time + 5.0:
                        for color, vehicle in vehicles_by_color.items():
                            initial_states.setdefault(color, self._captureVehicleState(vehicle))
                if not recording and len(initial_states) == 2:
                    # Both vehicles at their sketch start: record the initial state as before the run-up existed
                    recording = True
                    print("t = {:.2f} s: run-up finished, recording the drive".format(now))
                    self.plotSimulationCrashSketch(states=initial_states)
                    position_red.append(self.crash_analysis_log["vehicles"]["red"]["initial_position"])
                    positions_blue.append(self.crash_analysis_log["vehicles"]["blue"]["initial_position"])
                if not recording:
                    if sim_start_time is None:
                        sim_start_time = red_sensors["timer"]["time"]
                    self.bng.control.step(steps_per_iteration)
                    continue

                red_bbox.append(self.getBboxRect(vehicle_red)[0])
                blue_bbox.append(self.getBboxRect(vehicle_blue)[0])
                pos_r, dir_r, upv_r = self._vehiclePose(vehicle_red)
                pos_b, dir_b, upv_b = self._vehiclePose(vehicle_blue)
                wheelspeed_r = red_sensors["electrics"]["wheelspeed"] * 3.6
                wheelspeed_b = blue_sensors["electrics"]["wheelspeed"] * 3.6
                speed_r.append(red_sensors["electrics"]["wheelspeed"])
                speed_b.append(blue_sensors["electrics"]["wheelspeed"])
                direction_r.append(dir_r)
                direction_b.append(dir_b)
                up_r.append(upv_r)
                up_b.append(upv_b)
                position_red.append(pos_r)
                positions_blue.append(pos_b)
                sim_time_red.append(red_sensors["timer"]["time"])
                sim_time_blue.append(blue_sensors["timer"]["time"])
                if self.sensor_recorder is not None:
                    self.sensor_recorder.poll(red_sensors["timer"]["time"])
                if (red_sensors["damage"]["damage"] != 0 or blue_sensors["damage"]["damage"] != 0):
                    print("crashed !!!")
                    if (wheelspeed_r < 7 or wheelspeed_b < 7):
                        print("vehicles came to halt")
                        if self.sensor_recorder is not None:
                            self._recordPostCrashSensors(vehicle_red, vehicle_blue, steps_per_iteration)
                        break

                if sim_start_time is None:
                    sim_start_time = red_sensors["timer"]["time"]
                elif red_sensors["timer"]["time"] - sim_start_time > time_limit:
                    crashed = red_sensors["damage"]["damage"] != 0 or blue_sensors["damage"]["damage"] != 0
                    raise TimeoutError(
                        "The vehicles {} within {:.0f} s of the estimated crash time (t = {:.2f} s); "
                        "stopped the simulation at t = {:.2f} s".format(
                            "crashed but did not come to a halt" if crashed else "did not crash",
                            self.crash_timeout, estimated_crash_time, time_limit))
                self.bng.control.step(steps_per_iteration)
        finally:
            if self.sensor_recorder is not None:
                self.sensor_recorder.detach()  # also when the drive failed: keep what was recorded
            if self.bng is not None and self.bng.connection is not None:
                self.bng.control.resume()

        t1 = time.time()
        print("\nBeamNG scenario executed in =", t1 - t0)
        self.time_efficiency["beamng_executed"] = t1 - t0

        self.crash_analysis_log["vehicles"]["red"]["final_bboxes"] = red_bbox
        self.crash_analysis_log["vehicles"]["blue"]["final_bboxes"] = blue_bbox
        self.crash_analysis_log["vehicles"]["red"]["simulation_trajectory"] = position_red
        self.crash_analysis_log["vehicles"]["blue"]["simulation_trajectory"] = positions_blue
        self.crash_analysis_log["vehicles"]["red"]["rotations"] = direction_r
        self.crash_analysis_log["vehicles"]["blue"]["rotations"] = direction_b
        self.crash_analysis_log["vehicles"]["red"]["up_vectors"] = up_r
        self.crash_analysis_log["vehicles"]["blue"]["up_vectors"] = up_b
        self.crash_analysis_log["vehicles"]["red"]["wheel_speed"] = speed_r
        self.crash_analysis_log["vehicles"]["blue"]["wheel_speed"] = speed_b
        self.crash_analysis_log["vehicles"]["red"]["sim_time"] = sim_time_red
        self.crash_analysis_log["vehicles"]["blue"]["sim_time"] = sim_time_blue

    # Simulated seconds the sensors keep recording after CRISCE's drive ends (crash and halt), so that the
    # dataset contains the impact and its aftermath; CRISCE ends the drive at the first contact when one
    # vehicle stands still
    SENSOR_POST_CRASH_S = 2.0

    def _recordPostCrashSensors(self, vehicle_red, vehicle_blue, steps_per_iteration):
        """
        Keeps the simulation and the sensor recording running for SENSOR_POST_CRASH_S after the drive ended.
        The damage is polled first and postCrashDamage() uses it, so CRISCE's evaluation is the same as without
        sensor recording.
        """
        self._damage_at_halt = {color: self._pollVehicle(vehicle)
                                for color, vehicle in (("red", vehicle_red), ("blue", vehicle_blue))}
        start = self._damage_at_halt["red"]["timer"]["time"]
        while True:
            self.bng.control.step(steps_per_iteration)
            now = self._pollVehicle(vehicle_red)["timer"]["time"]
            self.sensor_recorder.poll(now)
            if now - start >= self.SENSOR_POST_CRASH_S:
                break
        print("Recorded sensors for {:.2f} s after the crash".format(now - start))

    def postCrashDamage(self):
        t0 = time.time()
        is_crashed = False
        damage_at_halt = getattr(self, "_damage_at_halt", None)
        for vehicle_color in self.vehicles:
            vehicle = self.crash_analysis_log["vehicles"][vehicle_color]["vehicle"]
            vehicle_sensor = damage_at_halt[vehicle_color] if damage_at_halt else self._pollVehicle(vehicle)
            if (vehicle_sensor["damage"]["damage"] > 0):
                is_crashed = True
                # crash_analysis_log["vehicles"][vehicle_color]["simulation_damage"] = dict()
                self.crash_analysis_log["vehicles"][vehicle_color]["crashed_happened"] = is_crashed
                self.crash_analysis_log["vehicles"][vehicle_color]["simulation_damage"] = vehicle_sensor["damage"][
                    "part_damage"]
                print(vehicle.vid, "crash happened !!!")
        t1 = time.time()
        # print("total time", t1-t0)
        self.time_efficiency["eval_crash_damage"] = t1 - t0

    def effectAndAccurayOfSimulation(self):
        t0 = time.time()
        self.log["vehicles"] = dict()

        for vehicle_color in self.vehicles:
            self.log["vehicles"][vehicle_color] = dict()

            int_impact_side = self.vehicles[vehicle_color]["impact_point_details"]["internal_impact_side"]
            ref_impact_side_values = list(
                self.vehicles[vehicle_color]["impact_point_details"]["reference_deformations"])
            try:
                sim_impact_side_values = list(
                    self.crash_analysis_log["vehicles"][vehicle_color]["simulation_damage"].keys())
            except:
                sim_impact_side_values = ["Observed_No-Damage-Reported", "Observed_No-Damage-Reportedn"]
            lenght_of_ref_values = len(ref_impact_side_values)
            lenght_of_sim_values = len(sim_impact_side_values)

            sim_impact_side_values = [sim_side_value.split("_", maxsplit=1)[1] for sim_side_value in
                                      sim_impact_side_values]

            crash_damage = list()

            for crash_side in self.crash_impact_model:
                side_values = set(self.crash_impact_model[crash_side])
                sim_side_values = set(sim_impact_side_values)
                difference = side_values.difference(sim_side_values)
                diff_per = (1 - len(difference) / len(side_values)) * 100
                crash_damage.append([diff_per, crash_side, side_values, sim_side_values])
                # print("crash side calculation", [diff_per, crash_side, side_values, sim_side_values])

            crash_damage = self._objectRows(crash_damage)
            print("\nCrash values reported by Beamng: \n", crash_damage[crash_damage[:, 0].argsort()][-3:])
            # print("\n crash values", crash_damage)
            crash_damage = crash_damage[crash_damage[:, 0].argsort()][-3:]

            for crash_values in crash_damage:

                crash_impact_hits = crash_values[0]
                sim_impact_side = crash_values[1]
                ref_side_values = list(crash_values[2])
                sim_side_values = list(crash_values[3])
                missed_values = list(crash_values[2].difference(crash_values[3]))
                out_of_bound = list(crash_values[3].difference(crash_values[2]))

                if crash_values[1] in ['front_left', 'front_right', 'front_mid']:
                    sim_impact_side = "front"
                elif crash_values[1] in ['rear_left', 'rear_mid', 'rear_right']:
                    sim_impact_side = "rear"
                elif crash_values[1] == "right_mid":
                    sim_impact_side = "right"
                elif crash_values[1] == "left_mid":
                    sim_impact_side = "left"

                if not self.sketch_type_external:
                    crash_impact_side = str.split(int_impact_side, "_")[0]
                    self.vehicles[vehicle_color]["impact_point_details"]["external_impact_side"] = "Internal"
                else:
                    ext_impact_side = self.vehicles[vehicle_color]["impact_point_details"]["external_impact_side"]
                    crash_impact_side = str.lower(ext_impact_side)

                crash_impact_match = crash_values[0]
                crash_impact_hits = len(
                    list(crash_values[2].intersection(crash_values[3])))  # len(sim_side_values) - len(missed_values)
                # crash_impact_hits   = (crash_impact_hits if crash_impact_hits >= 0 else 0)
                crash_impact_miss = len(missed_values)

                if sim_impact_side == crash_impact_side:
                    break

            print("\n")
            print("Vehicle", str.capitalize(vehicle_color))
            print("reference impact points from the crash sketch: ")
            print("\t", ref_side_values)
            print("count of reference impact points: ", len(ref_side_values))

            print("simulation impact points from the sensor damage: ")
            print("\t", sim_impact_side_values)
            print("count of simulation impact points: ", lenght_of_sim_values)

            self.crash_analysis_log["vehicles"][vehicle_color]["crash_side_generic"] = str.capitalize(crash_impact_side)
            self.crash_analysis_log["vehicles"][vehicle_color]["crash_side_specific"] = int_impact_side
            self.crash_analysis_log["vehicles"][vehicle_color]["crash_impact_match"] = crash_impact_match
            self.crash_analysis_log["vehicles"][vehicle_color]["crash_side_match"] = (
                    sim_impact_side == crash_impact_side)
            self.crash_analysis_log["vehicles"][vehicle_color]["crash_impact_hits"] = crash_impact_hits
            self.crash_analysis_log["vehicles"][vehicle_color]["crash_impact_miss"] = crash_impact_miss
            self.crash_analysis_log["vehicles"][vehicle_color]["missed_values"] = missed_values
            self.crash_analysis_log["vehicles"][vehicle_color]["out_of_bound"] = out_of_bound

            #### ---- For Storing  the log in the excel file for data analysis------- ####
            self.log["vehicles"][vehicle_color]["crash_side_generic"] = str.capitalize(crash_impact_side)
            self.log["vehicles"][vehicle_color]["crash_side_specific"] = int_impact_side
            self.log["vehicles"][vehicle_color]["crash_impact_match"] = crash_impact_match
            self.log["vehicles"][vehicle_color]["crash_side_match"] = (sim_impact_side == crash_impact_side)
            self.log["vehicles"][vehicle_color]["crash_impact_hits"] = crash_impact_hits
            self.log["vehicles"][vehicle_color]["crash_impact_miss"] = crash_impact_miss
            self.log["vehicles"][vehicle_color]["missed_values"] = missed_values
            self.log["vehicles"][vehicle_color]["out_of_bound"] = out_of_bound

            print("\nEffectiveness of simulation ")
            print("Hits = ", int(crash_impact_hits))
            print("Miss = ", len(missed_values))
            print("Crash Impact Side by CRISCE      = ", str.capitalize(crash_impact_side))
            if self.sketch_type_external:
                print("External Impact Side             = ",
                      str.capitalize(self.vehicles[vehicle_color]["impact_point_details"]["external_impact_side"]))
            print("Crash Impact Side Observed       = ", str.capitalize(crash_values[1]))  # .split("_")[0]))
            # print("Crash Impact Hits Percentage     = ", int((len(sim_side_values) - len(missed_values)) / len(ref_side_values) * 100), "%")
            print("Crash Impact Miss Percentage     = ", int(len(missed_values) / len(ref_side_values) * 100), "%")
            print("Crash Impact Match Succussfull   = ", crash_impact_match, "%")
            print("Crash Impact Side Match          = ", (sim_impact_side == crash_impact_side))
            print("Crash Impact Miss Values         = ", missed_values)
            print("Crash Impact Out-of-bound Values = ", out_of_bound)

        print("\n\n\nACCURACY OF THE SIMULATED IMPACTS")
        impact_acc_red = 50 * self.crash_analysis_log["vehicles"]["red"]["crash_side_match"]
        impact_acc_blue = 50 * self.crash_analysis_log["vehicles"]["blue"]["crash_side_match"]

        if (impact_acc_red + impact_acc_blue) == 100:
            print("TOTAL MATCH")
            simulated_impact = "TM"
        elif (impact_acc_red + impact_acc_blue) == 50:
            print("PARTIAL MATCH")
            simulated_impact = "PM"
        else:
            print("NO MATCH")
            simulated_impact = "NM"

        self.crash_analysis_log["vehicles"][vehicle_color]["simulated_impact"] = simulated_impact

        #### ---- For Storing  the log in the excel file for data analysis------- ####
        self.log["simulated_impact"] = simulated_impact

        t1 = time.time()
        print("\nBeamNG evaluation -- side impact calculated in =", t1 - t0)
        self.time_efficiency["eval_side_impact"] = t1 - t0

    """ 
    2. Quality of Environment:
        a. Road Geometry: Sketch roads comparison with Simulation roads (widths and lengths of the lanes).
        b. Initial Placement of the vehicles: Comparison of the initial vehicle placement in the sketch to the placement in the simulation.
        c. Orientation of Vehicles: Comparison of the orientation of the vehicles from sketch to simulation.
    """

    def distanceMetricComputation(self, point_1, point_2):
        return np.linalg.norm(point_1 - point_2)

    def geometricDifference(self, value_1, value_2):
        return (100 - (value_1 / value_2) * 100)

    ### a. Road Geometry

    def computeRoadGeometricSimilarity(self):
        t0 = time.time()
        road_geometry = 0
        # number_of_roads = 0
        for i, road_name in enumerate(self.crash_analysis_log["roads"]):
            sim_road_width = self.crash_analysis_log["roads"][road_name]["simulation_road_width"]
            sim_road_length = self.crash_analysis_log["roads"][road_name]["simulation_road_length"]
            sketch_road_width = self.roads["scaled_lane_width"][i]
            sketch_road_length = self.roads["scaled_lane_length"][i]
            width_similarity, length_similarity = False, False

            ### 1st Approach as the simulation values for road uses the Cat-Rom-Mull splines so the values will always
            ### be greater than the sketch values as the values elongated by the splines to ensures the smooth curves.
            if sim_road_width > sketch_road_width:
                width_similarity = True
            if sim_road_length > sketch_road_length:
                length_similarity = True
            if width_similarity == False or length_similarity == False:
                width_similarity = math.isclose(sim_road_width, sketch_road_width, abs_tol=6)
                length_similarity = math.isclose(sim_road_length, sketch_road_length, abs_tol=6)

            ### 2st Approach takes the difference between the sketch and simulation and the using geometric difference
            ### gives us the value for the either lenght or the width of the road.
            # width_difference    = self.distanceMetricComputation(np.array(sim_road_width), np.array(sketch_road_width))
            # width_similarity    = self.geometricDifference(width_difference, sketch_road_width)
            # length_difference   = self.distanceMetricComputation(np.array(sim_road_length), np.array(sketch_road_length))
            # length_similarity   = self.geometricDifference(length_difference, sketch_road_length)
            # road_similarity     = (0.5 * width_similarity + 0.5 * length_similarity) / 100

            self.crash_analysis_log["roads"][road_name]["width_similarity"] = width_similarity
            self.crash_analysis_log["roads"][road_name]["length_similarity"] = length_similarity
            if (width_similarity and length_similarity):
                road_similarity = 1
            elif (width_similarity or length_similarity):
                road_similarity = 0.5
            else:
                road_similarity = 0
            self.crash_analysis_log["roads"][road_name]["road_similarity"] = road_similarity
            road_geometry += road_similarity
            # number_of_roads += 1

            print(road_name)
            print("\tsketch road width      = ", sketch_road_width)
            print("\tsimulation road width  = ", sim_road_width)
            print("\tsketch road length     = ", sketch_road_length)
            print("\tsimulation road length = ", sim_road_length)
            print("\troad width similar     =  {} %", width_similarity)
            print("\troad length similar    =  {} %", length_similarity)
            print("\troad geomerty similar  =  {} %".format(road_similarity * 100))

        ## Calculating the road geometry similarity for the environment

        t1 = time.time()
        print("\nBeamNG evaluation -- Road Geometry calculated in =", t1 - t0)
        self.time_efficiency["eval_quality_road_geom"] = t1 - t0

        road_similarity = (road_geometry / len(self.crash_analysis_log["roads"]) * 100)

        #### ---- For Storing  the log in the excel file for data analysis------- ####
        self.log["road_similarity"] = road_similarity

        return road_similarity

    ### b and c. Initial Placement and Orientation of the Vehicles

    def computeVehiclesSimilarity(self):
        """ Compute Red and Blue Vehicle Orientataion and Initial placement Similarity """
        t0 = time.time()
        pos_sim = 0
        distorted_height = self.height * self.car_length_sim / self.car_length
        orient_sim = 0
        for vehicle_color in self.vehicles:
            # script_pos   = self.vehicles[vehicle_color]["trajectories"]["script_trajectory"]
            skt_pos = self.vehicles[vehicle_color]["snapshots"][0]["center_of_car"]
            x = skt_pos[0] * self.car_length_sim / self.car_length
            y = distorted_height - (skt_pos[1] * self.car_length_sim / self.car_length)
            # print("vehicle", vehicle_color, "postition = ", x, y)
            init_skt_pos = [x, y, 0]
            init_skt_dir = [self.vehicles[vehicle_color]["vehicle_info"]["0"]["angle_of_car"]]
            init_sim_pos = self.crash_analysis_log["vehicles"][vehicle_color]["initial_position"]
            init_sim_dir = [self.crash_analysis_log["vehicles"][vehicle_color]["initial_direction"]]

            position_distance = self.distanceMetricComputation(np.array(init_skt_pos), np.array(init_sim_pos))
            orientation_distance = self.distanceMetricComputation(np.array(init_skt_dir), np.array(init_sim_dir))
            position_similarity = (True if (position_distance < 2) else False)
            orientation_similarity = (True if (orientation_distance < 2) else False)
            self.crash_analysis_log["vehicles"][vehicle_color]["pos_sim"] = position_similarity
            self.crash_analysis_log["vehicles"][vehicle_color]["orient_sim"] = orientation_similarity
            pos_sim += position_similarity
            orient_sim += orientation_similarity

            print("\n", str.capitalize(vehicle_color), "Vehicle")
            print("\tinit_skt_pos =", init_skt_pos)
            print("\tinit_sim_pos =", init_sim_pos)
            print("\tinit_skt_dir =", init_skt_dir)
            print("\tinit_sim_dir =", init_sim_dir)
            print("\tsketch and simulation vehicle positions are similar    = ",
                  (True if (position_distance < 1) else False))
            print("\tsketch and simulation vehicle orientations are similar = ",
                  (True if (orientation_distance < 1) else False))

        t1 = time.time()
        print("\nBeamNG evaluation -- quality of Vehicle Orientataion and Initial placement calculated in =", t1 - t0)
        self.time_efficiency["eval_quality_orien_pos"] = t1 - t0

        #### ---- For Storing  the log in the excel file for data analysis------- ####
        placement_similarity = pos_sim / len(self.vehicles) * 100
        orientation_similarity = orient_sim / len(self.vehicles) * 100
        self.log["placement_similarity"] = placement_similarity
        self.log["orientation_similarity"] = orientation_similarity

        return (placement_similarity, orientation_similarity)

    def computeSimVehBboxCoord(self, sim_box):
        # sim_box = self.crash_analysis_log["vehicles"][v_color]["init_bbox"]
        distorted_height = self.height * self.car_length_sim / self.car_length
        fbl = sim_box['front_bottom_left'][:2]
        fbr = sim_box['front_bottom_right'][:2]
        rbr = sim_box['rear_bottom_right'][:2]
        rbl = sim_box['rear_bottom_left'][:2]
        sim_veh = np.asarray([fbl, fbr, rbr, rbl])
        sim_veh = np.array([tuple([temp[0], distorted_height - temp[1]]) for temp in sim_veh])
        sim_veh = sim_veh * self.car_length / self.car_length_sim
        # sim_veh  = np.int0(sim_veh)
        sim_veh = sim_veh.tolist()
        # sim_veh  = [tuple([temp[0], temp[1]]) for temp in sim_veh]
        return sim_veh

    def computeSktVehBboxCoord(self, v_color, snap_id):
        skt_veh = self.vehicles[v_color]["snapshots"][snap_id]["min_area_rect"]
        skt_veh = cv2.boxPoints(skt_veh)
        # skt_veh = np.int0(skt_veh)
        skt_veh = skt_veh.tolist()
        # skt_veh = [tuple(temp) for temp in skt_veh]
        return skt_veh

    def midOfVehicle(self, bbox):
        midpoint = ((bbox[0][0] + bbox[1][0] + bbox[2][0] + bbox[3][0]) / len(bbox),
                    (bbox[0][1] + bbox[1][1] + bbox[2][1] + bbox[3][1]) / len(bbox))
        return midpoint

    def createRectangle(self, image, box_points, color):
        for i in range(len(box_points) - 1):
            cv2.line(image, box_points[i], box_points[i + 1], color, thickness=2)
        cv2.line(image, box_points[0], box_points[-1], color, thickness=2)

    """ 
    3. Computing the Bounding Box trajectory Accuracy, IOU and Displacement Error
        a. Accuracy for the BBOX trajectory
        b. IOU (Overlap) Error
        c. Displacement Error
    """

    def computeBboxTrajectory(self, bbox_image, show_image):
        t0 = time.time()
        # bbox_image = image.copy()
        count = 0

        for v_color in self.vehicles:
            veh_iou = 0
            displacement = 0
            for snap_id in range(len(self.vehicles[v_color]["snapshots"])):
                skt_veh = self.computeSktVehBboxCoord(v_color, snap_id)
                high_iou_values = list()
                for sim_veh_bbox in self.crash_analysis_log["vehicles"][v_color]["final_bboxes"]:
                    sim_veh = self.computeSimVehBboxCoord(sim_veh_bbox)
                    skt_veh_poly = Polygon(skt_veh)
                    sim_veh_poly = Polygon(sim_veh)
                    iou = skt_veh_poly.intersection(sim_veh_poly).area / skt_veh_poly.union(sim_veh_poly).area
                    # print(iou)
                    if ((iou * 100) > 10):
                        high_iou_values.append([iou, skt_veh, sim_veh])
                    else:
                        continue

                high_iou_values = self._objectRows(high_iou_values)
                # print("high IoU values = ", high_iou_values)
                if len(high_iou_values) < 1:
                    continue
                # print("high IoU values = ", high_iou_values[high_iou_values[:,0].argsort()])
                highest_iou = high_iou_values[high_iou_values[:, 0].argsort()][-1]
                # print("Highest IoU = ", highest_iou)
                highest_iou = highest_iou.tolist()
                iou = highest_iou[0]
                skt_veh = highest_iou[1]
                sim_veh = highest_iou[2]
                # print("sketch vehicle midpoint      = ", midOfVehicle(skt_veh))
                # print("simulation vehicle midpoint  = ", midOfVehicle(sim_veh))
                aspect_ratio = self.car_length_sim / self.car_length
                d_error = self.distanceMetricComputation(np.array(self.midOfVehicle(skt_veh)),
                                                         np.array(self.midOfVehicle(sim_veh))) * aspect_ratio
                displacement = displacement + d_error
                # displacement_error.append((True if (d_error    < 5) else False))

                # self.distanceMetricComputation(np.array(init_skt_pos), np.array(init_sim_pos))
                # orientation_distance   = self.distanceMetricComputation(np.array(init_skt_dir), np.array(init_sim_dir))
                # position_similarity    = (True if (position_distance    < 2) else False)

                print("\nVehicle", v_color)
                print("\tVehicle snapshot   =", snap_id)
                print("\tIOU                = {} %".format(round(iou * 100, 2)))
                print("\tDisplacement Error in pixel(s)         =", d_error / aspect_ratio)
                print("\tDisplacement Error in meter(s)         =", d_error)
                print("\tTotal Displacement Error in meter(s)   =", displacement)
                # if ((iou*100) > 50):
                #     veh_iou +=1
                # else:
                #     veh_iou +=0

                if snap_id == (len(self.vehicles[v_color]["snapshots"]) - 1):
                    self.crash_analysis_log["vehicles"][v_color]["crash_veh_disp_error"] = d_error
                    self.crash_analysis_log["vehicles"][v_color]["crash_veh_IOU"] = round(iou * 100, 2)
                    self.log["vehicles"][v_color]["crash_veh_disp_error"] = d_error
                    self.log["vehicles"][v_color]["crash_veh_IOU"] = round(iou * 100, 2)
                else:
                    self.crash_analysis_log["vehicles"][v_color]["crash_veh_disp_error"] = "Undefined"
                    self.crash_analysis_log["vehicles"][v_color]["crash_veh_IOU"] = round(iou * 100, 2)
                    self.log["vehicles"][v_color]["crash_veh_disp_error"] = "Undefined"
                    self.log["vehicles"][v_color]["crash_veh_IOU"] = round(iou * 100, 2)

                veh_iou += iou * 100
                count += 20
                cv2.putText(bbox_image, "IoU: {:.2f}%".format(iou * 100), (10, 0 + count), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (0, 255, 0), 2)
                skt_veh = np.intp(skt_veh)
                sim_veh = np.intp(sim_veh)
                sim_veh = [tuple([temp[0], temp[1]]) for temp in sim_veh]
                skt_veh = [tuple(temp) for temp in skt_veh]

                # sketch vehicle BBox
                self.createRectangle(bbox_image, skt_veh, (0, 255, 0))
                # simulator vehicle BBox
                self.createRectangle(bbox_image, sim_veh, (0, 64, 255))

                # for i in range(len(skt_veh)):
                # cv2.circle(bbox_image, skt_veh[i], 3, (0, 255, 0), -1) ## sketch vehicle BBox
                # cv2.circle(bbox_image, sim_veh[i], 3, (0, 128, 255), -1) ## simulator vehicle BBox
                # cv2.imshow("bbox_image", bbox_image)
                if show_image:
                    cv2.imshow("bbox_image", bbox_image)
                    cv2.waitKey(400)

            self.crash_analysis_log["vehicles"][v_color]["cum_iou"] = (veh_iou / (
                    len(self.vehicles[v_color]["snapshots"]) * 100)) * 100
            self.crash_analysis_log["vehicles"][v_color]["cum_iou_error"] = 100 - self.crash_analysis_log["vehicles"][
                v_color]["cum_iou"]
            self.crash_analysis_log["vehicles"][v_color]["displacement_error"] = displacement / len(
                self.vehicles[v_color]["snapshots"])

            #### ---- For Storing  the log in the excel file for data analysis------- ####
            self.log["vehicles"][v_color]["cum_iou"] = (veh_iou / (len(self.vehicles[v_color]["snapshots"]) * 100)) * 100
            self.log["vehicles"][v_color]["cum_iou_error"] = 100 - self.crash_analysis_log["vehicles"][v_color][
                "cum_iou"]
            self.log["vehicles"][v_color]["displacement_error"] = displacement / len(self.vehicles[v_color]["snapshots"])

            print("\nAccuracy for the BBOX trajectory of the {} vehicles = {} % ".format(
                v_color, (veh_iou / (len(self.vehicles[v_color]["snapshots"]) * 100)) * 100))
            print("\nIOU (Overlap) Error =", self.crash_analysis_log["vehicles"][v_color]["cum_iou_error"])
            print("\nDisplacement Error ", displacement / len(self.vehicles[v_color]["snapshots"]))
        print("Overall Average IOU = ",
              (self.crash_analysis_log["vehicles"]["red"]["cum_iou"] +
               self.crash_analysis_log["vehicles"]["blue"]["cum_iou"]) / 2)

        cv2.imwrite(self.output_folder + '{}_sim_bbox_traj.jpg'.format(self.process_number), bbox_image)
        self.process_number += 1
        cv2.destroyAllWindows()
        t1 = time.time()
        print("\nBeamNG evaluation -- trajectory of movement in simulation =", t1 - t0)
        self.time_efficiency["eval_quality_traj"] = t1 - t0

    def computeSimulationAccuracy(self, road_similarity, placement_similarity, orientation_similarity):
        quality_of_environment = 0.33 * (
                0.33 * road_similarity + 0.33 * placement_similarity + 0.34 * orientation_similarity)
        quality_of_crash = 0.34 * (50 * self.crash_analysis_log["vehicles"]["red"]["crash_side_match"] +
                                   50 * self.crash_analysis_log["vehicles"]["blue"]["crash_side_match"])
        quality_of_trajecory = 0.33 * (0.5 * self.crash_analysis_log["vehicles"]["red"]["cum_iou"] +
                                       0.5 * self.crash_analysis_log["vehicles"]["blue"]["cum_iou"])
        simulation_accuracy = quality_of_environment + quality_of_crash + quality_of_trajecory

        print("\n")
        print("Quality_of_environment = {}, quality_of_crash = {}, quality_of_trajecory = {}".format(
            quality_of_environment, quality_of_crash, quality_of_trajecory))
        print("Crash Simulation Accuracy = ", simulation_accuracy, "%")

        #### ---- For Storing  the log in the excel file for data analysis------- ####
        self.log["red_side_match"] = self.crash_analysis_log["vehicles"]["red"]["crash_side_match"]
        self.log["blue_side_match"] = self.crash_analysis_log["vehicles"]["blue"]["crash_side_match"]
        self.log["red_cum_iou"] = self.crash_analysis_log["vehicles"]["red"]["cum_iou"]
        self.log["blue_cum_iou"] = self.crash_analysis_log["vehicles"]["blue"]["cum_iou"]
        self.log["quality_of_env"] = quality_of_environment
        self.log["quality_of_crash"] = quality_of_crash
        self.log["quality_of_traj"] = quality_of_trajecory
        self.log["simulation_accuracy"] = simulation_accuracy

        return simulation_accuracy

    def computeCrisceEfficiency(self):
        print("red cummulative IOU = {}, blue cummulative IOU = {}".format(
            self.crash_analysis_log["vehicles"]["red"]["cum_iou"],
            self.crash_analysis_log["vehicles"]["blue"]["cum_iou"]))

        vehicle_ext_time = self.time_efficiency["preprocess"] + self.time_efficiency["calc_crash_pt"] + \
                           self.time_efficiency["seq_movement"] + \
                           self.time_efficiency["tri_ext"] + self.time_efficiency["angle_cal"] + \
                           self.time_efficiency["oriented_nodes"] + self.time_efficiency["skt_veh_impact"]

        roads_ext_time = self.time_efficiency["road_ext"]

        traj_ext_time = self.time_efficiency["ext_snapshots"] + self.time_efficiency["ext_waypoint"] + \
                        self.time_efficiency["compute_bezier"] + \
                        self.time_efficiency["script_traj"]

        beamng_exe_time = self.time_efficiency["beamng_loaded"] + self.time_efficiency["beamng_executed"]

        eval_ext_time = self.time_efficiency["eval_crash_damage"] + self.time_efficiency["eval_side_impact"] + \
                        self.time_efficiency["eval_quality_road_geom"] + self.time_efficiency[
                            "eval_quality_orien_pos"] + \
                        self.time_efficiency["eval_quality_traj"]

        total_time = {"vehicles_extraction": vehicle_ext_time,
                      "roads_extraction": roads_ext_time,
                      "trajectory_extraction": traj_ext_time,
                      "beamng_execution": beamng_exe_time,
                      "evaluation_time": eval_ext_time}

        #### ---- For Storing  the log in the excel file for data analysis------- ####
        self.log["total_time"] = total_time

        return total_time

    def full_extent(self, ax, pad=0.0):
        """Get the full extent of an axes, including axes labels, tick labels, and
        titles."""
        # For text objects, we need to draw the figure first, otherwise the extents
        # are undefined.
        ax.figure.canvas.draw()
        items = ax.get_xticklabels() + ax.get_yticklabels()
        # items += [ax, ax.title, ax.xaxis.label, ax.yaxis.label]
        items += [ax, ax.title]
        bbox = Bbox.union([item.get_window_extent() for item in items])

        return bbox.expanded(1.1 + pad, 1.1 + pad)

    def plotCrisceEfficiency(self, total_time):
        # fig = plt.figure(figsize=(20,10))
        fig, (ax1, ax2) = plt.subplots(nrows=1, ncols=2, figsize=(16, 8))
        df1 = pd.DataFrame([total_time], columns=['vehicles_extraction', 'roads_extraction', 'trajectory_extraction',
                                                  'evaluation_time'])
        df2 = pd.DataFrame([total_time], columns=list(total_time.keys()))

        # Use ax1 to plot Time efficiency of CRISCE
        df1.plot(kind="bar", ax=ax1, title="Time efficiency of CRISCE")
        # ax1.set_title("Time efficiency of CRISCE")
        ax1.set_xticklabels(['values '], rotation=0)
        ax1.set_ylabel("time in seconds")
        extent_1 = self.full_extent(ax1).transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(self.output_folder + '{}_crisce_efficiency.jpg'.format(self.process_number), bbox_inches=extent_1)

        # Use ax2 to plot Time efficiency of CRISCE without BeamNG execution
        df2.plot(kind="bar", ax=ax2, title="Time efficiency of CRISCE without BeamNG execution")
        # ax2.set_title("Time efficiency of CRISCE without BeamNG execution")
        ax2.set_xticklabels(['values '], rotation=0)
        ax2.set_ylabel("time in seconds")
        extent_2 = self.full_extent(ax2).transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(self.output_folder + '{}_crisce_beamng_efficiency.jpg'.format(self.process_number),
                    bbox_inches=extent_2)

        # If you don't do tight_layout() you'll have weird overlaps
        plt.tight_layout()
        self.process_number += 1
        # plt.show()
        plt.close()

    def plot_crash(self, vehicle_red, vehicle_blue):
        self.plot_road(plt.gca())
        # self.plot_script(ax[row, 0])
        # self.plot_bbox(plt.gca())
        self.plot_bbox_rect(plt.gca(), vehicle=vehicle_red)
        self.plot_bbox_rect(plt.gca(), vehicle=vehicle_blue)
        # self.plot_overhead(ax[row, 1])

        plt.grid(False)
        plt.axis(False)
        plt.gca().invert_xaxis()
        plt.gca().invert_yaxis()
        # plt.show()
        plt.close()

    def traceVehicleBbox(self):
        Bbox = dict()
        vehicle_red = self.crash_analysis_log["vehicles"]["red"]["vehicle"]
        vehicle_blue = self.crash_analysis_log["vehicles"]["blue"]["vehicle"]
        Bbox[vehicle_red.vid] = self.crash_analysis_log["vehicles"]["red"]["final_bboxes"]
        Bbox[vehicle_blue.vid] = self.crash_analysis_log["vehicles"]["blue"]["final_bboxes"]
        # plt.figure(figsize=(30, 10))
        fig_traj, ax = plt.subplots(1, figsize=(30, 20))
        self.plot_road(ax, False)

        for vehicle in Bbox.keys():
            for i, veh_bbox in enumerate(Bbox[vehicle]):
                bbox = veh_bbox
                # boundary_x = veh_bbox[1]
                # boundary_y = veh_bbox[2]
                # bbox = vehicle.get_bbox()
                boundary_x = [
                    bbox['front_bottom_left'][0],
                    bbox['front_bottom_right'][0],
                    bbox['rear_bottom_right'][0],
                    bbox['rear_bottom_left'][0],
                ]
                boundary_y = [
                    bbox['front_bottom_left'][1],
                    bbox['front_bottom_right'][1],
                    bbox['rear_bottom_right'][1],
                    bbox['rear_bottom_left'][1],
                ]

                ax.fill(boundary_x, boundary_y, "r")
                if vehicle == "red_vehicle":
                    ax.fill(boundary_x, boundary_y, 'r-')
                else:
                    ax.fill(boundary_x, boundary_y, 'b-')

                triangle_coord = self.computeTriangle(bbox)
                # print(triangle_coord)
                # ax.Polygon(np.array(triangle_coord), closed=False, color="blue", alpha=0.3, fill=True, edgecolor=None)
                poly = plt.Polygon(np.array(triangle_coord), closed=False,
                                   color="white", alpha=1, fill=True, edgecolor=None)
                ax.add_patch(poly)

        # bounding_boxes_red.append(self.getBboxRect(vehicle=vehicle_red)[1:])
        # bounding_boxes_blue.append(self.getBboxRect(vehicle=vehicle_blue)[1:])

        # self.plot_bbox_rect(plt.gca(), vehicle=vehicle_red)
        # self.plot_bbox_rect(plt.gca(), vehicle=vehicle_blue)
        ### plot_overhead(ax[row, 1])

        plt.axis('off')

        plt.grid(False)
        plt.axis(False)
        plt.gca().invert_xaxis()
        plt.gca().invert_yaxis()
        plt.savefig(self.output_folder + '{}_trace_veh_BBOX.jpg'.format(self.process_number), bbox_inches='tight')
        self.process_number += 1
        # plt.show()
        plt.close()

    def close(self):
        """ Disconnects from BeamNG.tech and terminates the simulator process (BeamNGpy's quit_on_close). """
        if self.bng is None:
            return
        try:
            self.bng.close()
        finally:
            self.bng = None
