#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image, LaserScan
from cv_bridge import CvBridge
import cv2
import numpy as np


# ---------------------------------------------------------------------------
# Colour thresholds in HSV space
# ---------------------------------------------------------------------------

RED_LOWER_1 = np.array([0,   120,  70])
RED_UPPER_1 = np.array([10,  255, 255])
RED_LOWER_2 = np.array([170, 120,  70])
RED_UPPER_2 = np.array([180, 255, 255])

BROWN_LOWER = np.array([8,   80,  40])
BROWN_UPPER = np.array([22, 255, 180])

BLUE_LOWER  = np.array([100, 120,  80])
BLUE_UPPER  = np.array([130, 255, 255])


# ---------------------------------------------------------------------------
# Tunable parameters
# ---------------------------------------------------------------------------
LINEAR_SPEED     = 0.14   # m/s   – slower push = less overshoot on arcs
ANGULAR_SPEED    = 0.35   # rad/s – rotation speed for search / confirm

# Alignment – tighter so the robot is truly centred before pushing
ALIGN_TOLERANCE  = 12     # pixels – was 25; tighter deadband before committing
ALIGN_HYSTERESIS = 20     # pixels – was 40
KP_ANGULAR       = 0.004  # slightly higher gain to reach tight tolerance faster
MAX_ALIGN_SPEED  = 0.30   # rad/s
MIN_ALIGN_SPEED  = 0.06   # rad/s – lower floor for fine final adjustment

# Steering correction during approach – keeps box centred while driving
KP_STEER         = 0.002  # rad/s per pixel of lateral error while pushing
MAX_STEER        = 0.15   # rad/s – cap so we don't spin instead of drive

MIN_BOX_AREA     = 80     # px² – Lowered to see boxes further away
MIN_PATCH_AREA   = 300    # px²
PUSH_DURATION    = 4.0    # seconds
LIDAR_SAFE_DIST  = 0.30   # metres

REVERSE_DURATION = 3.8    # seconds - Increased to get a wider FOV after pushing
NUDGE_SPEED      = 0.08   # m/s
NUDGE_FORWARD    = 0.6    # seconds
NUDGE_BACK       = 0.6    # seconds

# Confirm phase settings
CONFIRM_FWD_SPEED = 0.12  # m/s during the forward hop
CONFIRM_FWD_TIME  = 1.5   # seconds to drive forward between spins


class TidyBotLevel1(Node):
    """
    Level 1 TidyBot: push ALL boxes off the red patch, regardless of colour.
    """

    def __init__(self):
        super().__init__('tidybot_level1')

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)

        self.bridge = CvBridge()
        self.create_subscription(Image,     '/limo/depth_camera_link/image_raw',
                                 self.image_callback, 10)
        self.create_subscription(LaserScan, '/scan',
                                 self.scan_callback,  10)

        self.latest_image   = None
        self.obstacle_ahead = False

        self.locked_target = None
        self.lock_age      = 0
        self.LOCK_MAX_AGE  = 8
        self._aligned      = False

        # Confirm state tracking variables
        self._confirm_phase    = 'spin1'
        self._confirm_rotation = 0.0
        self._confirm_timer    = None
        self._confirm_start    = None

        self._nudge_phase = 'idle'
        self._nudge_start = None

        self.STATE_SEARCH   = 'SEARCH'
        self.STATE_ALIGN    = 'ALIGN'
        self.STATE_APPROACH = 'APPROACH'
        self.STATE_REVERSE  = 'REVERSE'
        self.STATE_CONFIRM  = 'CONFIRM'
        self.STATE_DONE     = 'DONE'

        self.state = self.STATE_SEARCH

        self.create_timer(0.1, self.control_loop)
        self.get_logger().info('TidyBot Level 1 started – searching for red patch...')

    # -----------------------------------------------------------------------
    # Callbacks
    # -----------------------------------------------------------------------

    def image_callback(self, msg: Image):
        self.latest_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')

    def scan_callback(self, msg: LaserScan):
        n      = len(msg.ranges)
        half   = int(20 * n / 360.0)
        centre = n // 2
        forward = (msg.ranges[centre - half : centre] +
                   msg.ranges[centre : centre + half])
        valid = [r for r in forward if np.isfinite(r) and r > 0.0]
        self.obstacle_ahead = bool(valid) and min(valid) < LIDAR_SAFE_DIST

    # -----------------------------------------------------------------------
    # Perception helpers
    # -----------------------------------------------------------------------

    def detect_red_patch(self, hsv: np.ndarray) -> np.ndarray:
        m1 = cv2.inRange(hsv, RED_LOWER_1, RED_UPPER_1)
        m2 = cv2.inRange(hsv, RED_LOWER_2, RED_UPPER_2)
        return cv2.bitwise_or(m1, m2)

    def detect_boxes_on_patch(self, hsv: np.ndarray,
                              red_mask: np.ndarray) -> list:
        brown_mask = cv2.inRange(hsv, BROWN_LOWER, BROWN_UPPER)
        blue_mask  = cv2.inRange(hsv, BLUE_LOWER,  BLUE_UPPER)
        box_mask   = cv2.bitwise_or(brown_mask, blue_mask)

        # 1. Massive opening to brutally sever the pixels connecting adjacent cubes
        morph_kernel = np.ones((21, 21), np.uint8)
        box_mask = cv2.morphologyEx(box_mask, cv2.MORPH_OPEN, morph_kernel)

        # 2. Gentle dilation of red patch - just enough to smooth edges, NOT expand it
        kernel      = np.ones((5, 5), np.uint8)
        red_dilated = cv2.dilate(red_mask, kernel, iterations=1)

        contours, _ = cv2.findContours(box_mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        blobs = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < MIN_BOX_AREA:
                continue
            
            x, y, w, h = cv2.boundingRect(cnt)
            
            # 3. Define the "Feet" - strictly the bottom 10 pixels of the box
            # If the box is tiny (far away), just use the bottom half
            slice_height = min(10, max(1, h // 2))
            base_y1 = max(0, y + h - slice_height)
            base_y2 = min(box_mask.shape[0], y + h)
            
            roi = red_dilated[base_y1:base_y2, x:x+w]
            
            # If the literal base of the cube isn't on the red patch, ignore it
            if cv2.countNonZero(roi) == 0:
                continue

            # Calculate centroid for driving alignment
            M = cv2.moments(cnt)
            if M['m00'] > 0:
                cx = int(M['m10'] / M['m00'])
                cy = int(M['m01'] / M['m00'])
            else:
                cx = x + w // 2
                cy = y + h // 2

            # Pass the base_y1 and base_y2 values for the pink debug box
            blobs.append((cx, cy, area, x, y, w, h, base_y1, base_y2))

        return blobs

    # -----------------------------------------------------------------------
    # Motion helpers
    # -----------------------------------------------------------------------

    def publish_velocity(self, linear: float, angular: float):
        msg = Twist()
        msg.linear.x  = linear
        msg.angular.z = angular
        self.cmd_pub.publish(msg)

    def stop(self):
        self.publish_velocity(0.0, 0.0)

    # -----------------------------------------------------------------------
    # Main control loop
    # -----------------------------------------------------------------------

    def control_loop(self):
        if self.state == self.STATE_DONE:
            self.stop()
            return

        if self.latest_image is None:
            return

        frame  = self.latest_image.copy()
        hsv    = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h, w   = frame.shape[:2]
        img_cx = w // 2

        red_mask   = self.detect_red_patch(hsv)
        patch_area = int(np.sum(red_mask > 0))
        boxes      = self.detect_boxes_on_patch(hsv, red_mask)

        # ------------------------------------------------------------------ #
        # STATE: SEARCH (Simple continuous spin)                             #
        # ------------------------------------------------------------------ #
        if self.state == self.STATE_SEARCH:
            if patch_area < MIN_PATCH_AREA or len(boxes) == 0:
                self.publish_velocity(0.0, ANGULAR_SPEED)
                self.get_logger().info(
                    'Searching... patch=%d px  boxes=%d' % (patch_area, len(boxes)),
                    throttle_duration_sec=1.0)
            else:
                self.get_logger().info(
                    'Patch found with %d box(es) – aligning.' % len(boxes))
                self.state = self.STATE_ALIGN

        # ------------------------------------------------------------------ #
        # STATE: ALIGN                                                       #
        # ------------------------------------------------------------------ #
        elif self.state == self.STATE_ALIGN:
            if len(boxes) == 0:
                if self.locked_target is not None:
                    self.lock_age += 1
                    if self.lock_age > self.LOCK_MAX_AGE:
                        self.get_logger().info('Lock lost – returning to SEARCH.')
                        self.locked_target = None
                        self.lock_age      = 0
                        self._aligned      = False
                        self.state = self.STATE_SEARCH
                        return  
                else:
                    self.get_logger().info('No boxes visible – returning to SEARCH.')
                    self._aligned = False
                    self.state    = self.STATE_SEARCH
                    return

            if len(boxes) > 0:
                if self.locked_target is not None:
                    lx, ly = self.locked_target
                    target = min(boxes, key=lambda b: abs(b[0]-lx) + abs(b[1]-ly))
                else:
                    target = max(boxes, key=lambda b: b[1])  # lowest = nearest
                
                # Extract unpacked values cleanly
                bx, by = target[0], target[1]
                self.locked_target = (bx, by)
                self.lock_age = 0
            else:
                bx, by = self.locked_target

            error     = bx - img_cx
            threshold = ALIGN_HYSTERESIS if self._aligned else ALIGN_TOLERANCE

            if abs(error) > threshold:
                self._aligned = False
                raw     = KP_ANGULAR * abs(error)
                angular = max(MIN_ALIGN_SPEED, min(MAX_ALIGN_SPEED, raw))
                angular = -angular if error > 0 else angular
                self.publish_velocity(0.0, angular)
                self.get_logger().info('Aligning: error=%d px  cmd=%.3f rad/s'
                                       % (error, angular), throttle_duration_sec=0.5)
            else:
                self._aligned = True
                self.stop()
                self.get_logger().info('Aligned (error=%d px) – pushing box.' % error)
                self.state = self.STATE_APPROACH
                self._approach_start = self.get_clock().now()

        # ------------------------------------------------------------------ #
        # STATE: APPROACH                                                    #
        # ------------------------------------------------------------------ #
        elif self.state == self.STATE_APPROACH:
            elapsed = (self.get_clock().now() - self._approach_start).nanoseconds * 1e-9

            if self.obstacle_ahead and elapsed < 0.5:
                self.get_logger().warn('Obstacle too early – re-aligning.')
                self.stop()
                self.state = self.STATE_ALIGN
                return

            if elapsed < PUSH_DURATION:
                steer = 0.0
                if len(boxes) > 0:
                    if self.locked_target is not None:
                        lx, ly  = self.locked_target
                        tracked = min(boxes, key=lambda b: abs(b[0]-lx) + abs(b[1]-ly))
                    else:
                        tracked = max(boxes, key=lambda b: b[1])
                    
                    bx, by = tracked[0], tracked[1]
                    self.locked_target = (bx, by)

                    error = bx - img_cx
                    raw   = KP_STEER * error
                    steer = -max(-MAX_STEER, min(MAX_STEER, raw))

                self.publish_velocity(LINEAR_SPEED, steer)
                self.get_logger().info(
                    'Pushing... (%.1f / %.1f s)  steer=%.3f rad/s'
                    % (elapsed, PUSH_DURATION, steer),
                    throttle_duration_sec=0.5)
            else:
                self.stop()
                self.get_logger().info('Push complete. Reversing...')
                self._reverse_start = self.get_clock().now()
                self._nudge_phase   = 'idle'
                self.state = self.STATE_REVERSE

        # ------------------------------------------------------------------ #
        # STATE: REVERSE                                                     #
        # ------------------------------------------------------------------ #
        elif self.state == self.STATE_REVERSE:
            elapsed = (self.get_clock().now() - self._reverse_start).nanoseconds * 1e-9

            if elapsed < REVERSE_DURATION:
                self.publish_velocity(-LINEAR_SPEED, 0.0)
                return

            if self._nudge_phase == 'idle':
                self.stop()
                self._nudge_phase = 'forward'
                self._nudge_start = self.get_clock().now()
                self.get_logger().info('Reverse done – nudging to clear blind spot.')
                return

            nudge_elapsed = (self.get_clock().now() - self._nudge_start).nanoseconds * 1e-9

            if self._nudge_phase == 'forward':
                if nudge_elapsed < NUDGE_FORWARD:
                    self.publish_velocity(NUDGE_SPEED, 0.0)
                    return
                if len(boxes) > 0:
                    self.get_logger().info('Box revealed during nudge – re-aligning.')
                    self.locked_target = None
                    self.lock_age      = 0
                    self._aligned      = False
                    self.state = self.STATE_ALIGN
                    return
                self.stop()
                self._nudge_phase = 'back'
                self._nudge_start = self.get_clock().now()
                return

            if self._nudge_phase == 'back':
                if nudge_elapsed < NUDGE_BACK:
                    self.publish_velocity(-NUDGE_SPEED, 0.0)
                    return
                self.stop()
                self._nudge_phase = 'done'

            if self._nudge_phase == 'done':
                if len(boxes) == 0 or patch_area < MIN_PATCH_AREA:
                    self.get_logger().info('No boxes visible – running confirmation scan...')
                    self._confirm_phase    = 'spin1'
                    self._confirm_rotation = 0.0
                    self._confirm_timer    = self.get_clock().now()
                    self._confirm_start    = None
                    self.state = self.STATE_CONFIRM
                else:
                    self.get_logger().info('%d box(es) remain – re-aligning.' % len(boxes))
                    self.locked_target = None
                    self.lock_age      = 0
                    self._aligned      = False
                    self.state = self.STATE_ALIGN

        # ------------------------------------------------------------------ #
        # STATE: CONFIRM – 360 Spin -> Move Forward -> 360 Spin              #
        # ------------------------------------------------------------------ #
        elif self.state == self.STATE_CONFIRM:
            # If a box appears at ANY point during confirmation, abort and align
            if len(boxes) > 0:
                self.get_logger().info('Box found during confirmation – re-aligning.')
                self.locked_target = None
                self.lock_age      = 0
                self._aligned      = False
                self.state = self.STATE_ALIGN
                return

            now = self.get_clock().now()
            if self._confirm_timer is None:
                self._confirm_timer = now

            elapsed = (now - self._confirm_timer).nanoseconds * 1e-9
            self._confirm_timer = now

            FULL_ROTATION = 2 * np.pi  # 360 degrees

            if self._confirm_phase == 'spin1':
                self._confirm_rotation += ANGULAR_SPEED * elapsed
                if self._confirm_rotation < FULL_ROTATION:
                    self.publish_velocity(0.0, ANGULAR_SPEED)
                    self.get_logger().info('Confirming: Spin 1 (%.0f%%)' 
                                           % (100 * self._confirm_rotation / FULL_ROTATION), 
                                           throttle_duration_sec=1.0)
                else:
                    self.stop()
                    self._confirm_phase = 'forward'
                    self._confirm_start = now
                    self.get_logger().info('Confirming: Spin 1 complete. Moving forward.')

            elif self._confirm_phase == 'forward':
                fwd_elapsed = (now - self._confirm_start).nanoseconds * 1e-9
                if fwd_elapsed < CONFIRM_FWD_TIME:
                    if self.obstacle_ahead:
                        self.get_logger().warn('Obstacle ahead! Skipping forward move.')
                        self._confirm_phase = 'spin2'
                        self._confirm_rotation = 0.0
                    else:
                        self.publish_velocity(CONFIRM_FWD_SPEED, 0.0)
                        self.get_logger().info('Confirming: Moving forward', throttle_duration_sec=1.0)
                else:
                    self.stop()
                    self._confirm_phase = 'spin2'
                    self._confirm_rotation = 0.0
                    self.get_logger().info('Confirming: Forward move complete. Starting Spin 2.')

            elif self._confirm_phase == 'spin2':
                self._confirm_rotation += ANGULAR_SPEED * elapsed
                if self._confirm_rotation < FULL_ROTATION:
                    self.publish_velocity(0.0, ANGULAR_SPEED)
                    self.get_logger().info('Confirming: Spin 2 (%.0f%%)' 
                                           % (100 * self._confirm_rotation / FULL_ROTATION), 
                                           throttle_duration_sec=1.0)
                else:
                    self.stop()
                    self.get_logger().info('DONE – patch is clear!')
                    self.state = self.STATE_DONE

        self._publish_debug_view(frame, red_mask, boxes)

    # -----------------------------------------------------------------------
    # Debug visualisation
    # -----------------------------------------------------------------------

    def _publish_debug_view(self, frame, red_mask, boxes):
        overlay = np.zeros_like(frame)
        overlay[red_mask > 0] = (0, 0, 180)
        debug = cv2.addWeighted(frame, 0.7, overlay, 0.3, 0)

        # Draw box outlines, feet check zones, and crosshairs
        for (bx, by, area, x, y, w, h, base_y1, base_y2) in boxes:
            # Draw Bounding Box Outline (Yellow)
            cv2.rectangle(debug, (x, y), (x + w, y + h), (0, 255, 255), 2)
            
            # Draw the "Feet" Check Zone (Pink) so you can see exactly what it's checking
            cv2.rectangle(debug, (x, base_y1), (x + w, base_y2), (255, 0, 255), -1) 
            
            # Draw Centroid Crosshair (Red)
            cv2.drawMarker(debug, (bx, by), (0, 0, 255), cv2.MARKER_CROSS, 15, 2)
            cv2.putText(debug, 'box', (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        h_img, w_img = frame.shape[:2]
        cv2.line(debug, (w_img // 2, 0), (w_img // 2, h_img), (200, 200, 200), 1)
        cv2.putText(debug, 'State: ' + self.state, (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(debug, 'Boxes on patch: %d' % len(boxes), (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        cv2.imshow('TidyBot Level 1 Debug', debug)
        cv2.waitKey(1)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(args=None):
    rclpy.init(args=args)
    node = TidyBotLevel1()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('Shutting down TidyBot Level 1.')
    finally:
        node.stop()
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
