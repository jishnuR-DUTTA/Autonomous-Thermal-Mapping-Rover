#!/usr/bin/env python3

import csv
import math
import os

import rclpy
from rclpy.node import Node

from nav_msgs.msg import Odometry
from std_msgs.msg import Float32
from visualization_msgs.msg import Marker, MarkerArray


class ThermalSensor(Node):

    def __init__(self):
        super().__init__('thermal_sensor')

        # ==========================================
        # 1. SIMULATED WAREHOUSE HOTSPOTS
        # (x, y, maximum temperature)
        # ==========================================

        self.hotspots = [
            (0.0, 0.0, 85.0),
            (5.0, -1.0, 72.0),
            (7.0, 3.0, 95.0),
        ]

        # ==========================================
        # 2. THERMAL CONFIGURATION
        # ==========================================

        self.ambient_temperature = 25.0

        # Radius of thermal influence around hotspots
        self.thermal_influence_radius = 3.0

        # Threshold for hotspot detection
        self.hot_temperature_threshold = 60.0

        # ==========================================
        # 3. HEATMAP CONFIGURATION
        # ==========================================

        self.map_resolution = 0.5

        # Radius around rover that gets thermally scanned
        self.scan_radius = 1.5

        # Stores maximum observed temperature per cell
        self.heatmap_cells = {}

        # ==========================================
        # 4. ROBOT POSITION
        # ==========================================

        self.robot_x = 0.0
        self.robot_y = 0.0
        self.have_odom = False

        # Prevent duplicate hotspot CSV entries
        self.recorded_hotspots = set()

        # ==========================================
        # 5. CSV FILE
        # ==========================================

        self.csv_path = os.path.expanduser(
            '~/thermal_rover_ws/thermal_map_gradient.csv'
        )

        os.makedirs(os.path.dirname(self.csv_path), exist_ok=True)

        file_is_empty = (
            not os.path.exists(self.csv_path)
            or os.path.getsize(self.csv_path) == 0
        )

        self.csv_file = open(
            self.csv_path,
            'a',
            newline='',
            buffering=1
        )

        self.csv_writer = csv.writer(self.csv_file)

        if file_is_empty:
            self.csv_writer.writerow([
                'hotspot_id',
                'x',
                'y',
                'temperature_c'
            ])

        # ==========================================
        # 6. ODOMETRY SUBSCRIBER
        # ==========================================

        self.odom_sub = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10
        )

        # ==========================================
        # 7. TEMPERATURE PUBLISHER
        # ==========================================

        self.temp_pub = self.create_publisher(
            Float32,
            '/thermal/temperature',
            10
        )

        # ==========================================
        # 8. HOTSPOT MARKER PUBLISHER
        # ==========================================

        self.marker_pub = self.create_publisher(
            MarkerArray,
            '/thermal/markers',
            10
        )

        # ==========================================
        # 9. HEATMAP PUBLISHER
        # ==========================================

        self.heatmap_pub = self.create_publisher(
            MarkerArray,
            '/thermal/heatmap',
            10
        )

        # ==========================================
        # 10. TIMER
        # ==========================================

        self.timer = self.create_timer(
            0.5,
            self.detect_temperature
        )

        self.get_logger().info(
            'Advanced thermal mapping started. '
            f'CSV: {self.csv_path}'
        )

    # ==============================================
    # ODOMETRY CALLBACK
    # ==============================================

    def odom_callback(self, msg):

        self.robot_x = msg.pose.pose.position.x
        self.robot_y = msg.pose.pose.position.y

        self.have_odom = True

    # ==============================================
    # DISTANCE-BASED TEMPERATURE CALCULATION
    # ==============================================

    def calculate_temperature(self, x, y):

        temperature = self.ambient_temperature
        nearest_index = None
        nearest_distance = float('inf')

        for index, (hx, hy, max_temp) in enumerate(self.hotspots):

            distance = math.hypot(
                x - hx,
                y - hy
            )

            if distance < nearest_distance:
                nearest_distance = distance
                nearest_index = index

            # Temperature gradually decreases with distance
            if distance < self.thermal_influence_radius:

                influence = (
                    1.0 - distance / self.thermal_influence_radius
                )

                estimated_temp = (
                    self.ambient_temperature
                    + (max_temp - self.ambient_temperature)
                    * influence
                )

                temperature = max(
                    temperature,
                    estimated_temp
                )

        return temperature, nearest_index, nearest_distance

    # ==============================================
    # TEMPERATURE TO COLOR CONVERSION
    # ==============================================

    def temperature_to_color(self, temperature):

        # Temperature color anchors:
        # 25 C = Blue
        # 40 C = Green
        # 55 C = Yellow
        # 70 C = Orange
        # 85 C = Red

        color_points = [
            (25.0, (0.0, 0.0, 1.0)),
            (40.0, (0.0, 1.0, 0.0)),
            (55.0, (1.0, 1.0, 0.0)),
            (70.0, (1.0, 0.4, 0.0)),
            (85.0, (1.0, 0.0, 0.0)),
        ]

        if temperature <= 25.0:
            return 0.0, 0.0, 1.0

        if temperature >= 85.0:
            return 1.0, 0.0, 0.0

        for i in range(len(color_points) - 1):

            t1, c1 = color_points[i]
            t2, c2 = color_points[i + 1]

            if t1 <= temperature <= t2:

                ratio = (temperature - t1) / (t2 - t1)

                red = c1[0] + ratio * (c2[0] - c1[0])
                green = c1[1] + ratio * (c2[1] - c1[1])
                blue = c1[2] + ratio * (c2[2] - c1[2])

                return red, green, blue

        return 0.0, 0.0, 1.0

    # ==============================================
    # RECORD DETECTED HOTSPOTS
    # ==============================================

    def record_hotspot(self, index):

        if index in self.recorded_hotspots:
            return

        hx, hy, max_temp = self.hotspots[index]

        self.csv_writer.writerow([
            index,
            round(hx, 3),
            round(hy, 3),
            max_temp
        ])

        self.recorded_hotspots.add(index)

        self.get_logger().warning(
            f'NEW HOTSPOT DETECTED: {max_temp:.1f} C '
            f'at ({hx:.2f}, {hy:.2f})'
        )

    # ==============================================
    # PUBLISH ORIGINAL HOTSPOT MARKERS
    # ==============================================

    def publish_thermal_markers(self):

        marker_array = MarkerArray()

        for index, (x, y, temperature) in enumerate(self.hotspots):

            marker = Marker()

            marker.header.frame_id = 'odom'
            marker.header.stamp = self.get_clock().now().to_msg()

            marker.ns = 'thermal_hotspots'
            marker.id = index
            marker.type = Marker.SPHERE
            marker.action = Marker.ADD

            marker.pose.position.x = float(x)
            marker.pose.position.y = float(y)
            marker.pose.position.z = 0.25
            marker.pose.orientation.w = 1.0

            marker.scale.x = 0.5
            marker.scale.y = 0.5
            marker.scale.z = 0.5

            marker.color.r, marker.color.g, marker.color.b = (
                self.temperature_to_color(temperature)
            )

            marker.color.a = 1.0
            marker.lifetime.sec = 0

            marker_array.markers.append(marker)

            # Temperature text label
            label = Marker()

            label.header = marker.header
            label.ns = 'thermal_labels'
            label.id = index
            label.type = Marker.TEXT_VIEW_FACING
            label.action = Marker.ADD

            label.pose.position.x = float(x)
            label.pose.position.y = float(y)
            label.pose.position.z = 0.7
            label.pose.orientation.w = 1.0

            label.scale.z = 0.25

            label.color.r = 1.0
            label.color.g = 1.0
            label.color.b = 1.0
            label.color.a = 1.0

            label.text = f'{temperature:.1f} C'
            label.lifetime.sec = 0

            marker_array.markers.append(label)

        self.marker_pub.publish(marker_array)

    # ==============================================
    # UPDATE THERMAL GRID
    # ==============================================

    def update_heatmap(self):

        # Determine number of cells to scan
        cell_radius = math.ceil(
            self.scan_radius / self.map_resolution
        )

        # Current rover grid position
        center_x = math.floor(
            self.robot_x / self.map_resolution
        )

        center_y = math.floor(
            self.robot_y / self.map_resolution
        )

        # Scan nearby cells around the rover
        for dx in range(-cell_radius, cell_radius + 1):

            for dy in range(-cell_radius, cell_radius + 1):

                grid_x = center_x + dx
                grid_y = center_y + dy

                # Centre coordinates of this cell
                cell_world_x = (
                    grid_x * self.map_resolution
                    + self.map_resolution / 2.0
                )

                cell_world_y = (
                    grid_y * self.map_resolution
                    + self.map_resolution / 2.0
                )

                # Limit scanning to a circular area
                scan_distance = math.hypot(
                    cell_world_x - self.robot_x,
                    cell_world_y - self.robot_y
                )

                if scan_distance > self.scan_radius:
                    continue

                # Estimate temperature at this cell
                cell_temp, _, _ = self.calculate_temperature(
                    cell_world_x,
                    cell_world_y
                )

                cell_key = (grid_x, grid_y)

                # Retain the maximum observed temperature
                previous_temp = self.heatmap_cells.get(
                    cell_key,
                    self.ambient_temperature
                )

                self.heatmap_cells[cell_key] = max(
                    previous_temp,
                    cell_temp
                )

        # ==========================================
        # CREATE RVIZ MARKERS
        # ==========================================

        marker_array = MarkerArray()

        for index, ((grid_x, grid_y), temp) in enumerate(
            self.heatmap_cells.items()
        ):

            marker = Marker()

            marker.header.frame_id = 'odom'
            marker.header.stamp = self.get_clock().now().to_msg()

            marker.ns = 'thermal_heatmap'
            marker.id = index

            marker.type = Marker.CUBE
            marker.action = Marker.ADD

            marker.pose.position.x = (
                grid_x * self.map_resolution
                + self.map_resolution / 2.0
            )

            marker.pose.position.y = (
                grid_y * self.map_resolution
                + self.map_resolution / 2.0
            )

            # Slightly above the warehouse floor
            marker.pose.position.z = 0.06
            marker.pose.orientation.w = 1.0

            marker.scale.x = self.map_resolution
            marker.scale.y = self.map_resolution
            marker.scale.z = 0.08

            # Smooth temperature color
            red, green, blue = self.temperature_to_color(temp)

            marker.color.r = red
            marker.color.g = green
            marker.color.b = blue
            marker.color.a = 0.9

            marker.lifetime.sec = 0

            marker_array.markers.append(marker)

        self.heatmap_pub.publish(marker_array)

    # ==============================================
    # MAIN TEMPERATURE DETECTION LOOP
    # ==============================================

    def detect_temperature(self):

        if not self.have_odom:
            return

        # Calculate actual simulated reading at rover position
        temperature, hotspot_index, distance = (
            self.calculate_temperature(
                self.robot_x,
                self.robot_y
            )
        )

        # Log hotspot when temperature reaches threshold
        if (
            hotspot_index is not None
            and distance < self.thermal_influence_radius
            and temperature >= self.hot_temperature_threshold
        ):
            self.record_hotspot(hotspot_index)

        # Publish temperature
        temperature_msg = Float32()
        temperature_msg.data = float(temperature)

        self.temp_pub.publish(temperature_msg)

        # Terminal status
        self.get_logger().info(
            f'Position: ({self.robot_x:.2f}, '
            f'{self.robot_y:.2f}) | '
            f'Temperature: {temperature:.1f} C'
        )

        # Update accumulated heat map
        self.update_heatmap()

        # Publish original hotspot markers
        self.publish_thermal_markers()

    # ==============================================
    # CLEANUP
    # ==============================================

    def destroy_node(self):

        self.csv_file.close()
        super().destroy_node()


# ==============================================
# MAIN FUNCTION
# ==============================================

def main(args=None):

    rclpy.init(args=args)

    node = ThermalSensor()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

